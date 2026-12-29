# Regression guard against Symbolics / SymbolicUtils code-generation drift.
#
# The rewrite rules in `src/codegen/expression_rewriting.jl` work on the syntax tree rather than on
# its printed form, but they still rely on properties of that tree which are implementation details
# of Symbolics/SymbolicUtils and are not documented upstream:
#
#   * the emitted code is an anonymous `function` with one argument per symbolic array it was given,
#     in the order they were given                          -> argument_substitutions
#   * a data argument is only ever read one entry at a time  -> index_by_batch
#   * the array constructor takes the array type as its first argument, filled in with the type of
#     one of the arguments                                   -> use_generic_array_constructor
#   * the in-place form prepends its output argument, and addresses it with a single *linear* index
#     whatever the shape of the equation                     -> accumulate_into_output
#
# If an upstream release changes any of that, the rules would stop matching. Most of them then throw
# by themselves; this test asserts the properties directly, so that drift fails here with a clear
# message rather than surfacing as a confusing downstream error. Both code-generation modes are
# checked: with `cse = true` (the default) the body holds intermediate bindings for shared
# subexpressions, which the rules must survive too.

using SymbolicNeuralNetworks
using SymbolicNeuralNetworks: Jacobian, derivative, generated_expression,
                              parameter_arguments,
                              function_arguments_and_body, callee_name, postwalk,
                              use_generic_array_constructor, _output_aliases,
                              _rewrite_body, accumulate_into_output, function_expression,
                              InPlaceBatchedFunction, OutOfPlaceBatchedFunction,
                              SymbolicUtils, RuntimeGeneratedFunctions
using AbstractNeuralNetworks: Chain, Dense, NeuralNetwork, params
using Symbolics
using Test
import Random

Random.seed!(123)

# Two layers: a single `Dense` has no repeated subexpressions, so CSE would not kick in and the
# CSE-binding assertion below would be vacuous.
c = Chain(Dense(2, 3, tanh), Dense(3, 2, tanh))
snn = SymbolicNeuralNetwork(c)
nn = NeuralNetwork(c)
soutput = Symbolics.variables(:y, 1:2)

"Collect every node of `expr` for which `predicate` holds."
function collect_nodes(predicate, expr)
    found = []
    postwalk(expr) do node
        predicate(node) && push!(found, node)
        node
    end
    found
end

"Every single-index read `name[i]` / `getindex(name, i)` in `expr`."
function reads_of(expr, name::Symbol)
    collect_nodes(expr) do node
        node isa Expr || return false
        (node.head === :ref && length(node.args) == 2 && node.args[1] === name) ||
            (callee_name(node) === :getindex && length(node.args) == 3 &&
             node.args[2] === name)
    end
end

"Every occurrence of the symbol `name` in `expr`, whether it is a read or not."
occurrences_of(expr, name::Symbol) = collect_nodes(node -> node === name, expr)

"Every local variable binding `name = …` in `expr` whose bound symbol is read at least twice."
function shared_bindings(expr)
    bindings = collect_nodes(expr) do node
        node isa Expr && node.head === :(=) && node.args[1] isa Symbol
    end
    filter(bindings) do node
        name = node.args[1]
        length(occurrences_of(expr, name)) - count(b -> b.args[1] === name, bindings) >= 2
    end
end

function build(equation, svariables...; inplace, cse)
    _, arrays = parameter_arguments(params(snn))
    generated_expression(
        Symbolics.scalarize(equation), svariables, arrays; inplace = inplace, cse = cse)
end

@testset "out-of-place codegen, $ndata data argument(s), cse = $cse" for (ndata, equation, svariables) in [
        (1, c(snn.input, params(snn)), (snn.input,)),
        (2, (c(snn.input, params(snn)) - soutput) .^ 2, (snn.input, soutput))],
    cse in (false, true)

    expression = build(equation, svariables...; inplace = false, cse = cse)
    names, body = function_arguments_and_body(expression)

    # one argument per data variable, then one per parameter array, in that order
    @test length(names) == ndata + length(first(parameter_arguments(params(snn))))
    @test allunique(names)

    # the array constructor takes a type derived from one of the arguments (inline or via a
    # temporary) and `use_generic_array_constructor` rewrites every call to `Array`
    constructors = collect_nodes(node -> callee_name(node) === :create_array, body)
    @test !isempty(constructors)
    @test all(node -> node.args[2] !== :Array, constructors)

    # apart from that, every data argument is read one entry at a time and never used as a whole
    fixed = use_generic_array_constructor(body)
    fixed_constructors = collect_nodes(node -> callee_name(node) === :create_array, fixed)
    @test length(fixed_constructors) == length(constructors)
    @test all(node -> node.args[2] === :Array, fixed_constructors)
    for i in 1:ndata
        @test !isempty(reads_of(fixed, names[i]))
        @test length(occurrences_of(fixed, names[i])) == length(reads_of(fixed, names[i]))
    end

    # CSE must actually have happened, otherwise this is a re-run of the `cse = false` case
    @test !isempty(shared_bindings(body)) == cse
end

@testset "in-place codegen, $ndata data argument(s), $name, cse = $cse" for (ndata, name, equation, svariables) in [
        (1, "vector-valued", c(snn.input, params(snn)), (snn.input,)),
        (1, "matrix-valued", derivative(Jacobian(snn)), (snn.input,)),
        (2, "vector-valued", (c(snn.input, params(snn)) - soutput) .^ 2,
            (snn.input, soutput))],
    cse in (false, true)

    expression = build(equation, svariables...; inplace = true, cse = cse)
    @test !isnothing(expression)
    names, body = function_arguments_and_body(expression)

    # the output argument is prepended and is *not* counted in the numbering of the others
    @test length(names) == 1 + ndata + length(first(parameter_arguments(params(snn))))
    output_names = _output_aliases(body, names[1])

    # the output is addressed with a single linear index (directly, via a local alias, or via a
    # constant-run helper), whatever the shape of the equation, which is what lets
    # `accumulate_into_output` offset the writes by the batch index
    scalar_writes = collect_nodes(body) do node
        node isa Expr && node.head === :(=) && node.args[1] isa Expr &&
            node.args[1].head === :ref && node.args[1].args[1] ∈ output_names
    end
    batch_writes = collect_nodes(body) do node
        callee_name(node) ∈ (:setarray_constant_fill!, :setarray_constant_run!) &&
            length(node.args) == 5 && node.args[2] ∈ output_names
    end
    @test all(w -> length(w.args[1].args) == 2, scalar_writes)   # linear, never cartesian
    @test all(w -> w.args[3] isa AbstractVector{<:Integer}, batch_writes)
    total_writes = length(scalar_writes) +
                   sum(w -> length(w.args[3]), batch_writes; init = 0)
    @test total_writes == length(Symbolics.scalarize(equation))

    for i in 1:ndata
        @test !isempty(reads_of(body, names[1 + i]))
    end
end

# `Symbolics.build_function` emits no in-place form for a scalar equation, which is why those take
# the out-of-place path. If that ever changes, the scalar special cases become dead code.
@testset "scalar equations still have no in-place form, cse = $cse" for cse in (false, true)
    @test isnothing(build(sum(c(snn.input, params(snn))), snn.input; inplace = true, cse = cse))
end

# End-to-end guard: even if every property above holds, the assembled function must still evaluate
# correctly over a batch.
@testset "the assembled function is correct over a batch, cse = $cse" for cse in (false, true)
    f = build_nn_function(c(snn.input, params(snn)), snn; cse = cse)
    x = rand(2, 5)
    @test f(x, params(nn)) ≈ reduce(hcat, [c(x[:, k], params(nn)) for k in axes(x, 2)])
end

# Exercise `SymbolicUtils.Code.fast_toexpr` directly so both codegen shapes are verified even when
# `Symbolics.build_function(; cse = true)` does not select it.
if isdefined(SymbolicUtils.Code, :fast_toexpr) && isdefined(Symbolics, :VartypeT)
    @testset "fast_toexpr codegen end-to-end" begin
        function build_fast(eq, svariables...)
            _, arrays = parameter_arguments(params(snn))
            eqs = Symbolics.scalarize(eq)
            ir = SymbolicUtils.IRStructure{Symbolics.VartypeT}()
            for item in eqs
                SymbolicUtils.populate_ir!(ir, Symbolics.unwrap(item))
            end
            conv = (ex, st) -> SymbolicUtils.Code.fast_toexpr(ex, ir, copy(st.rewrites))
            Symbolics.build_function(
                eqs, svariables..., arrays...; expression = Val{true}, cse = false, conv = conv)
        end

        paths, _ = parameter_arguments(params(snn))
        ps = params(nn)
        x = rand(2, 5)
        eq = Symbolics.scalarize(c(snn.input, params(snn)))
        ref_hcat = reduce(hcat, [c(x[:, k], ps) for k in axes(x, 2)])

        for (label, target_eq, expected_hcat, expected_helper) in [
            ("vector", eq, ref_hcat, nothing),
            ("constant fill", Num[eq[1], 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, 3.0, eq[2]],
                vcat(ref_hcat[1:1, :], fill(3.0, 8, 5), ref_hcat[2:2, :]),
                :setarray_constant_fill!),
            ("constant run", Num[eq[1], 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5, eq[2]],
                vcat(ref_hcat[1:1, :], repeat(collect(1.5:1.0:8.5), 1, 5), ref_hcat[2:2, :]),
                :setarray_constant_run!)
        ]
            oop_ex, iip_ex = build_fast(target_eq, snn.input)

            # Out-of-place: `use_generic_array_constructor` strips the temporary `typeof` binding.
            oop_body = _rewrite_body(oop_ex, (:x1,), paths, nothing)
            oop_constructors = collect_nodes(
                n -> callee_name(n) === :create_array, oop_body)
            @test !isempty(oop_constructors)
            @test all(n -> n.args[2] === :Array, oop_constructors)
            oop_kern = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(
                SymbolicNeuralNetworks, SymbolicNeuralNetworks,
                function_expression((:x1, :ps, :k), oop_body))
            for reduction in (hcat, +)
                f_oop = OutOfPlaceBatchedFunction{1}(oop_kern, size(target_eq), reduction)
                expected = reduction === hcat ? expected_hcat :
                           vec(sum(expected_hcat; dims = 2))
                @test f_oop(view(x, :, :), ps) ≈ expected
            end

            # In-place: follows output alias and handles constant-run calls.
            if !isnothing(expected_helper) &&
               isdefined(SymbolicUtils.Code, expected_helper)
                @test !isempty(collect_nodes(
                    n -> callee_name(n) === expected_helper, iip_ex))
            end
            for reduction in (hcat, +)
                iip_body = _rewrite_body(iip_ex, (:x1,), paths, :out)
                iip_body = accumulate_into_output(iip_body, :out, reduction, length(target_eq))
                iip_kern = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(
                    SymbolicNeuralNetworks, SymbolicNeuralNetworks,
                    function_expression((:out, :x1, :ps, :k), iip_body))
                f_iip = InPlaceBatchedFunction{1}(iip_kern, size(target_eq), reduction)
                expected = reduction === hcat ? expected_hcat :
                           vec(sum(expected_hcat; dims = 2))
                @test f_iip(x, ps) ≈ expected
            end
        end
    end
end
