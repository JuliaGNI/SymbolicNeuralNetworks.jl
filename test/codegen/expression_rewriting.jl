# Unit tests for the rewrite rules in `src/codegen/expression_rewriting.jl`.
#
# Each rule is exercised on both forms in which `SymbolicUtils` refers to a function: by symbol and
# by embedding the function *object* in the tree. A rule that matches only the symbol silently does
# nothing on real generated code — and, in the case of `index_by_batch`, still produces a result
# that is correct for the first sample of a batch, which makes the bug invisible in a smoke test.

using SymbolicNeuralNetworks
using SymbolicNeuralNetworks: postwalk, callee_name, function_arguments_and_body,
                              function_expression,
                              argument_substitutions, access_expression, substitute_symbols,
                              use_generic_array_constructor, use_base_mapreduce,
                              index_by_batch,
                              accumulate_into_output
using Test
# `SymbolicUtils` and `RuntimeGeneratedFunctions` are reached through the package rather than
# imported, so that the test suite does not need them as dependencies of its own.
using SymbolicNeuralNetworks: SymbolicUtils, RuntimeGeneratedFunctions

@testset "callee_name recognises every form" begin
    @test callee_name(:(getindex(x, 1))) === :getindex
    @test callee_name(Expr(:call, Base.getindex, :x, 1)) === :getindex
    @test callee_name(:(SymbolicUtils.Code.create_array(Array))) === :create_array
    @test callee_name(Expr(:call, GlobalRef(Base, :sin), :x)) === :sin
    @test callee_name(:(x[1])) === nothing
    @test callee_name(:x) === nothing
end

@testset "postwalk visits children first and does not revisit results" begin
    # `f` would loop forever if the symbol it inserts were visited again
    @test postwalk(node -> node === :a ? :(a + 1) : node, :(a * 2)) == :((a + 1) * 2)
end

@testset "function_arguments_and_body" begin
    expr = :(function (u, v)
        ;u + v;
    end)
    names, body = function_arguments_and_body(expr)
    @test names == [:u, :v]
    # round-trip: renaming the arguments is all `function_expression` has to do
    @test function_expression((:a, :b), body) == Expr(:function, :((a, b)), body)
    @test function_arguments_and_body(function_expression((:a, :b), body))[1] == [:a, :b]

    @test_throws ArgumentError function_arguments_and_body(:(x + 1))
    @test_throws ArgumentError function_arguments_and_body(:(function f(u)
        ;u;
    end))
end

@testset "argument_substitutions maps arguments by position" begin
    substitutions = argument_substitutions(
        [:a, :b, :c, :d], (:x1, :x2), ((:L1, :W), (:L1, :b));
        output_name = nothing)
    @test substitutions[:a] == :x1
    @test substitutions[:b] == :x2
    @test substitutions[:c] == :(ps.L1.W)
    @test substitutions[:d] == :(ps.L1.b)

    # the in-place form prepends an output argument, which shifts everything else along
    with_output = argument_substitutions([:o, :a, :c], (:x1,), ((:L1, :W),); output_name = :out)
    @test with_output[:o] == :out
    @test with_output[:a] == :x1
    @test with_output[:c] == :(ps.L1.W)

    @test_throws ArgumentError argument_substitutions([:a], (:x1,), ((:L1,),); output_name = nothing)
end

@testset "access_expression" begin
    @test access_expression(:ps, ()) == :ps
    @test access_expression(:ps, (:L1,)) == :(ps.L1)
    @test access_expression(:ps, (:L1, :W)) == :(ps.L1.W)
end

@testset "substitute_symbols" begin
    @test substitute_symbols(:(a + b), Dict{Symbol, Any}(:a => :(ps.L1))) == :(ps.L1 + b)
    # the substituted expression must not be substituted into again
    @test substitute_symbols(:a, Dict{Symbol, Any}(:a => :(ps.a), :ps => :nope)) == :(ps.a)
end

@testset "use_generic_array_constructor ($form)" for (form, expr) in ("symbol callee" =>
    :((SymbolicUtils.Code.create_array)(typeof(ˍ₋arg1), nothing, Val{1}(), a)),
    "function callee" => Expr(:call, SymbolicUtils.Code.create_array,
    Expr(:call, :typeof, :ˍ₋arg1), :nothing, :(Val{1}()), :a))
    rewritten = use_generic_array_constructor(expr)
    @test rewritten.args[2] === :Array
    @test rewritten.args[3:end] == expr.args[3:end]
    @test rewritten.args[1] == expr.args[1]   # the callee is left alone
end

@testset "use_generic_array_constructor leaves other calls alone" begin
    @test use_generic_array_constructor(:(f(typeof(x), y))) == :(f(typeof(x), y))
    @test use_generic_array_constructor(:(create_array(Array, y))) ==
          :(create_array(Array, y))
end

@testset "use_generic_array_constructor ($form, temporary typeof binding)" for (form, typeof_callee, ca_callee) in (
    ("symbol callees", :typeof, :(SymbolicUtils.Code.create_array)),
    ("function callees", typeof, SymbolicUtils.Code.create_array))
    expr = Expr(:block,
        :(__misc1 = x1),
        Expr(:(=), :__misc0, Expr(:call, typeof_callee, :__misc1)),
        :(local v0 = x1[1]),
        Expr(:(=), :__misc2, Expr(:call, ca_callee, :__misc0, :nothing, :(Val{1}()), :v0)))
    rewritten = use_generic_array_constructor(expr)
    # The create_array first argument is replaced and both dead typeof temporaries are pruned.
    @test length(rewritten.args) == 2
    @test rewritten.args[1] == :(local v0 = x1[1])
    @test rewritten.args[2] ==
          Expr(:(=), :__misc2, Expr(:call, ca_callee, :Array, :nothing, :(Val{1}()), :v0))
end

@testset "use_generic_array_constructor keeps shared aliases and reassigned names" begin
    shared = Expr(:block,
        :(local t1 = x1),
        :(local t0 = typeof(t1)),
        :(a = t1[1]),
        :(SymbolicUtils.Code.create_array(t0, nothing, Val{1}(), a)))
    rewritten = use_generic_array_constructor(shared)
    # `t0` is dead and dropped, while `t1` is still read by `a = t1[1]` and stays.
    @test length(rewritten.args) == 3
    @test rewritten.args[1] == :(local t1 = x1)
    @test rewritten.args[2] == :(a = t1[1])
    @test rewritten.args[3] ==
          :(SymbolicUtils.Code.create_array(Array, nothing, Val{1}(), a))

    reassigned = Expr(:block,
        :(t0 = typeof(x1)),
        :(t0 = Vector),
        :(SymbolicUtils.Code.create_array(t0, nothing, Val{1}(), a)))
    @test use_generic_array_constructor(reassigned) == reassigned
end

@testset "use_base_mapreduce" begin
    @test use_base_mapreduce(:(Symbolics._mapreduce(
        identity, +, x, Colon(), (:init => false,)))) ==
          :(mapreduce(identity, +, x; dims = Colon()))
    @test use_base_mapreduce(:(mapreduce(identity, +, x))) == :(mapreduce(identity, +, x))
end

@testset "index_by_batch ($form)" for (form, expr, expected) in [
    ("ref form", :(x1[1] + x1[2]), :(x1[1, k] + x1[2, k])),
    ("getindex symbol", :(getindex(x1, 1)), :(getindex(x1, 1, k))),
    ("getindex object", Expr(:call, Base.getindex, :x1, 1),
        Expr(:call, Base.getindex, :x1, 1, :k))]
    @test index_by_batch(expr, (:x1,)) == expected
end

@testset "index_by_batch only touches the data arguments" begin
    # parameters are read the same way but must keep their single index
    @test index_by_batch(:(x1[1] * ps.L1.W[2]), (:x1,)) == :(x1[1, k] * ps.L1.W[2])
    @test index_by_batch(:(x1[1] + x2[1]), (:x1, :x2)) == :(x1[1, k] + x2[1, k])
    @test index_by_batch(:(x1[1] + x2[1]), (:x1,)) == :(x1[1, k] + x2[1])
end

@testset "index_by_batch rejects a data argument used as a whole" begin
    @test_throws ArgumentError index_by_batch(:(sum(x1)), (:x1,))
    @test_throws ArgumentError index_by_batch(:(A[x1]), (:x1,))
    @test_throws r"^ArgumentError: the generated code uses the data argument `x1` other than by indexing" index_by_batch(
        :(y = x1), (:x1,))
end

@testset "accumulate_into_output, reduce = hcat" begin
    @test accumulate_into_output(:(out[1] = a), :out, hcat, 1) ==
          :(out[1 + (k - 1) * 1] = a)
    body = Expr(:block, :(out[1] = a), :(out[2] = b))
    @test accumulate_into_output(body, :out, hcat, 2) ==
          Expr(:block, :(out[1 + (k - 1) * 2] = a), :(out[2 + (k - 1) * 2] = b))
end

@testset "accumulate_into_output, reduce = +" begin
    body = Expr(:block, :(out[1] = a), :(out[2] = b))
    @test accumulate_into_output(body, :out, +, 2) ==
          Expr(:block, :(out[1] += a), :(out[2] += b))
end

@testset "accumulate_into_output follows output aliases" begin
    aliased = Expr(:block,
        :(local cse0 = out),
        :(idx0 = 1),
        :(idx1 = 2),
        :(cse0[idx0] = a),
        :(cse0[idx1] = b))
    @test accumulate_into_output(aliased, :out, hcat, 2) == Expr(:block,
        :(local cse0 = out),
        :(idx0 = 1),
        :(idx1 = 2),
        :(cse0[idx0 + (k - 1) * 2] = a),
        :(cse0[idx1 + (k - 1) * 2] = b))
    @test accumulate_into_output(aliased, :out, +, 2) == Expr(:block,
        :(local cse0 = out),
        :(idx0 = 1),
        :(idx1 = 2),
        :(cse0[idx0] += a),
        :(cse0[idx1] += b))

    chained = Expr(:block, :(a = out), :(b = a), :(b[1] = v))
    @test accumulate_into_output(chained, :out, +, 1) ==
          Expr(:block, :(a = out), :(b = a), :(b[1] += v))

    reassigned_sym = Expr(:block, :(a = out), :(a = other), :(out[1] = x), :(a[1] = y))
    @test accumulate_into_output(reassigned_sym, :out, hcat, 1) == Expr(:block,
        :(a = out), :(a = other), :(out[1 + (k - 1) * 1] = x), :(a[1] = y))

    reassigned_call = Expr(:block, :(a = out), :(a = zeros(1)), :(out[1] = x), :(a[1] = y))
    @test accumulate_into_output(reassigned_call, :out, +, 1) == Expr(:block,
        :(a = out), :(a = zeros(1)), :(out[1] += x), :(a[1] = y))

    chained_reassigned = Expr(
        :block, :(a = out), :(b = a), :(a = other), :(out[1] = x), :(b[1] = y))
    @test accumulate_into_output(chained_reassigned, :out, +, 1) == Expr(:block,
        :(a = out), :(b = a), :(a = other), :(out[1] += x), :(b[1] = y))
end

@testset "accumulate_into_output handles constant-run calls ($idxs_label, inbounds = $ib)" for (idxs_label, idxs) in (
        ("UnitRange", 2:9), ("Vector", [2, 3, 4, 5, 6, 7, 8, 9])),
    ib in (true, false)

    fill_body = Expr(:block,
        :(local cse0 = out),
        :(cse0[1] = x1[1, k]),
        Expr(:(=), :_, Expr(:call, :setarray_constant_fill!, :cse0, idxs, 3.0, Val(ib))),
        :(cse0[10] = x1[2, k]))
    run_vals = Float64[1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5]
    run_body = Expr(:block,
        :(local cse0 = out),
        :(cse0[1] = x1[1, k]),
        Expr(:(=), :_, Expr(
            :call, :setarray_constant_run!, :cse0, idxs, run_vals, Val(ib))),
        :(cse0[10] = x1[2, k]))

    x = [10.0 20.0 30.0; -1.0 -2.0 -3.0]
    for (body, mid_vals) in ((fill_body, fill(3.0, 8)), (run_body, run_vals))
        # hcat
        rw_hcat = accumulate_into_output(body, :out, hcat, 10)
        f_hcat = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(
            SymbolicNeuralNetworks, SymbolicNeuralNetworks,
            function_expression((:out, :x1, :k), rw_hcat))
        out_hcat = fill(NaN, 10, 3)
        for k in 1:3
            f_hcat(out_hcat, x, k)
        end
        expected = vcat(x[1:1, :], repeat(mid_vals, 1, 3), x[2:2, :])
        @test out_hcat == expected

        # +
        rw_sum = accumulate_into_output(body, :out, +, 10)
        f_sum = RuntimeGeneratedFunctions.RuntimeGeneratedFunction(
            SymbolicNeuralNetworks, SymbolicNeuralNetworks,
            function_expression((:out, :x1, :k), rw_sum))
        out_sum = zeros(10)
        for k in 1:3
            f_sum(out_sum, x, k)
        end
        @test out_sum == vec(sum(expected; dims = 2))
    end
end

# Without this check a rule that stopped matching would leave a kernel that still compiles and runs,
# but writes every sample of the batch into the same place.
@testset "accumulate_into_output insists on one write per equation entry" begin
    body = Expr(:block, :(out[1] = a), :(out[2] = b))
    @test_throws ArgumentError accumulate_into_output(body, :out, hcat, 3)
    @test_throws ArgumentError accumulate_into_output(body, :out, hcat, 1)
    @test_throws ArgumentError accumulate_into_output(:(result[1] = a), :out, hcat, 1)
    @test_throws r"^ArgumentError: expected 1 `out\[i\] = …` assignments in the generated code, found 0" accumulate_into_output(
        :(out[1, 1] = a), :out, hcat, 1)
    fill_body = Expr(:(=), :_, Expr(
        :call, :setarray_constant_fill!, :out, 1:8, 0, Val(true)))
    @test_throws r"^ArgumentError: expected 7 `out\[i\] = …` assignments in the generated code, found 8" accumulate_into_output(
        fill_body, :out, hcat, 7)
    cart_body = Expr(:(=), :_,
        Expr(:call, :setarray_constant_fill!, :out, [CartesianIndex(1, 1)], 0, Val(true)))
    @test_throws r"^ArgumentError: expected 1 `out\[i\] = …` assignments in the generated code, found 0" accumulate_into_output(
        cart_body, :out, hcat, 1)
end
