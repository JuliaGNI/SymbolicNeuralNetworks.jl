# What a generated function costs to call, in bytes.
#
# `type_stability.jl` pins that the built functions *infer*; nothing pinned what they *allocate*, and
# issue #55 is what that gap cost. Laying equation sets out over
# `NeuralNetworkParameters.ParameterLayout` in 0.6 — in place of the local `FlatSlice` of 0.5 — put a
# `map` over a closure on the per-call path, in two places: `unflatten_batch` here, and the
# `unflatten` the un-batched case delegates to upstream. Julia 1.10 did not always elide that
# closure, so the suite was green on every version while a dependent package measured 1.85x the
# allocations on 1.10 and had to ship a version-conditional ceiling to stay green itself. 1.10 is
# below the floor now; the record stays because the rows below quote what each call cost "with #55
# open" and are bounded against it. Neither walk is a `map` now: both are written out as `@generated`
# flat bodies at literal indices, which have no closure to elide and so what they cost cannot depend
# on whether a Julia elides one. Each passed through a `Base.tail` chain on the way — the upstream
# one until `NeuralNetworkParameters` 0.2.2, this one until 0.7.1 — and left it for the reason
# `src/codegen/equation_sets.jl` records beside this walk.
#
# The two halves are separable, and the rows below say which is which:
#
#   * the *single-sample* rows go through `NeuralNetworkParameters.unflatten` and nothing of this
#     package's, so they measure the upstream half — 1056 and 800 bytes with #55 open, and the figure
#     depends only on which `NeuralNetworkParameters` is resolved. `Project.toml` lower-bounds it at
#     0.2.2 for exactly this reason: against 0.2.0 or 0.1.1 the two ceilings here are unreachable.
#     0.2.2 moved them again, and downwards — 768 to 560 and 512 to 352 — because it writes its
#     across-children walks out as `@generated` bodies instead of `Base.tail` chains and so
#     materialises no temporary tuple per branch. The ceilings below came down with them.
#
#     That bound is a range and not a pin, so what has to hold is that *every* version it admits
#     delivers these figures, not that one does. Both of the versions it currently admits were
#     measured, and they agree: 0.2.2 and 0.2.3 give the same four numbers on both Julias below.
#     0.2.3 removes `LeafLayout`'s unread `prototype` field, which halves the node count of a
#     layout's type and so moves what building one costs to *compile*; no `LeafLayout` is built per
#     call, and nothing here moves. Re-measure when the range admits a version nobody has run.
#   * the *batch* rows go through `unflatten_batch`, and their figure depends only on this package —
#     2320 and 1424 with #55 open, 2048 and 1184 now, on every `NeuralNetworkParameters` tried. 0.7.1
#     made that walk `@generated` too; that is a *compile*-cost fix and it moves these figures by
#     nothing, which `scripts/batched_walk_cost.jl` is the harness for.
#
# The ceilings are the same on every Julia version, deliberately. A `VERSION`-conditional ceiling is
# the accommodation issue #55 exists to remove, and one here would hide exactly the class of
# regression that issue was. Measured on 1.12.7: 128 and 144 bytes for the bare function on a sample
# and on a batch, 560 and 2048 for the equation set, 352 and 1184 for `split_result`. 1.13.0-rc3 gave
# the same six figures when they were last recorded. Each ceiling is set from the largest figure
# measured rather than from a rule about which version is dearest.
#
# Each ceiling sits between two measured figures: above the largest this call costs on any supported
# Julia, and below what the same call cost while #55 was open. A gate that the regression it was
# written for would have passed is not a gate, so the margin is deliberately narrower than the round
# 1.5x it is tempting to reach for. Both bounds are recorded beside each number.
#
# A number here tripping therefore means one of two things: a genuine regression, or a new Julia that
# costs more for reasons of its own. `scripts/allocation_comparison.jl` prints the same figures broken
# out by layer, which is what tells the two apart. Re-run it across the supported versions before
# changing a ceiling, and keep the recorded bounds up to date.
#
# Every allocation check reads through `min_allocated` (`test/helpers/allocations.jl`), a function
# barrier that warms up the call and takes the minimum of five warm readings. A `@testset` body is a
# closure, so an `@allocated` written directly in one measures boxed captures, and a single warm
# reading can carry a stray runtime allocation.

using SymbolicNeuralNetworks
using SymbolicNeuralNetworks: Jacobian, derivative, symbolic_parameter_gradient,
                              promoted_eltype,
                              split_result, unflatten_batch
using AbstractNeuralNetworks: Chain, Dense, NeuralNetwork, params
using NeuralNetworkParameters: NetworkParameters, flatten
using Test
import Random

include(joinpath(@__DIR__, "..", "helpers", "allocations.jl"))

Random.seed!(123)

const HIDDEN = 4
const BATCH_SIZE = 8

# `promoted_eltype` has to fold to a constant: the in-place path allocates the array its kernel writes
# into *before* the kernel runs, so an element type that is not known at compile time makes that
# allocation, the kernel call and everything after it dynamically dispatched. Compared rather than
# returned, because returning a `Type` across a function barrier boxes it whether it folded or not.
eltype_folds(x, ps) = promoted_eltype(x, ps) === Float64

# Helpers for the `min_allocated` unit tests: each allocating helper escapes its vector into a `Ref`
# so compiler escape analysis cannot elide the heap allocation.
alloc_vec!(sink) = (sink[] = Vector{Float64}(undef, 16); nothing)
noop_add(x) = x + 1
count_call!(calls) = (calls[] += 1; nothing)

function alloc_on_call!(calls, sink, target)
    calls[] += 1
    if calls[] == target
        sink[] = Vector{Float64}(undef, 64)
    end
    return nothing
end

function alloc_except_call!(calls, sink, quiet_call)
    calls[] += 1
    if calls[] != quiet_call
        sink[] = Vector{Float64}(undef, 64)
    end
    return nothing
end

function alloc_after_warmup!(calls, sink)
    calls[] += 1
    if calls[] > 1
        sink[] = Vector{Float64}(undef, 16)
    end
    return nothing
end

function record_kw!(calls, ok, expected, a, b; n = 0, scale = 1)
    calls[] += 1
    ok[] &= ((a, b, n, scale) == expected)
    return a * scale + b + n
end

function alloc_if_kw!(sink; allocate = false)
    if allocate
        sink[] = Vector{Float64}(undef, 16)
    end
    return nothing
end

# `NonlinearIntegrators`' `ShallowNet` basis, the shape issue #55 was measured on.
c = Chain(Dense(1, HIDDEN, tanh), Dense(HIDDEN, 1, identity; use_bias = false))
snn = SymbolicNeuralNetwork(c)
nn = NeuralNetwork(c)
ps = params(nn)

sample = [0.5]
batch = rand(1, BATCH_SIZE)

@testset "min_allocated" begin
    sink = Ref(Float64[])
    calls = Ref(0)

    # Positive controls: the barrier observes real heap allocations.
    @test min_allocated(alloc_vec!, sink) > 0
    @test min_allocated(collect, sample) > 0
    @test min_allocated(noop_add, 1) == 0

    # `n < 1` is rejected before invoking `f`.
    for (bad_n, pattern) in (
        (0, r"^ArgumentError: min_allocated requires n >= 1, got 0$"),
        (-1, r"^ArgumentError: min_allocated requires n >= 1, got -1$"),
        (-5, r"^ArgumentError: min_allocated requires n >= 1, got -5$")
    )
        calls[] = 0
        @test_throws pattern min_allocated(bad_n, count_call!, calls)
        @test calls[] == 0
    end

    # Warm-up call is excluded from the measured minimum; default `n = 5` makes 6 calls total.
    calls[] = 0
    @test min_allocated(alloc_on_call!, calls, sink, 1) == 0
    @test calls[] == 6

    # An allocation on every measured reading is reported even when the warm-up call does not allocate.
    calls[] = 0
    @test min_allocated(alloc_after_warmup!, calls, sink) > 0
    @test calls[] == 6

    # A stray spike on the first measured reading is rejected.
    calls[] = 0
    @test min_allocated(alloc_on_call!, calls, sink, 2) == 0
    @test calls[] == 6

    # A stray spike on a middle measured reading is rejected.
    calls[] = 0
    @test min_allocated(alloc_on_call!, calls, sink, 4) == 0
    @test calls[] == 6

    # A stray spike on the final reading (`n + 1`) is rejected for both default and explicit `n`.
    calls[] = 0
    @test min_allocated(alloc_on_call!, calls, sink, 6) == 0
    @test calls[] == 6

    calls[] = 0
    @test min_allocated(3, alloc_on_call!, calls, sink, 4) == 0
    @test calls[] == 4

    # The final reading (`n + 1`) contributes to the minimum for both default and explicit `n`.
    calls[] = 0
    @test min_allocated(alloc_except_call!, calls, sink, 6) == 0
    @test calls[] == 6

    calls[] = 0
    @test min_allocated(3, alloc_except_call!, calls, sink, 4) == 0
    @test calls[] == 4

    # Explicit `n = 1` runs one warm-up call and one measured call.
    calls[] = 0
    @test min_allocated(1, alloc_on_call!, calls, sink, 1) == 0
    @test calls[] == 2

    calls[] = 0
    @test min_allocated(1, alloc_on_call!, calls, sink, 2) > 0
    @test calls[] == 2

    # Positional and keyword arguments — including a keyword named `n` — are forwarded on every call.
    ok = Ref(true)
    calls[] = 0
    @test min_allocated(record_kw!, calls, ok, (2, 3, 7, 4), 2, 3; n = 7, scale = 4) == 0
    @test calls[] == 6
    @test ok[]

    ok[] = true
    calls[] = 0
    @test min_allocated(2, record_kw!, calls, ok, (5, 6, 9, 3), 5, 6; n = 9, scale = 3) == 0
    @test calls[] == 3
    @test ok[]

    @test min_allocated(alloc_if_kw!, sink; allocate = true) > 0
    @test min_allocated(alloc_if_kw!, sink; allocate = false) == 0
end

@testset "the element type folds to a constant" begin
    @test min_allocated(eltype_folds, sample, ps) == 0
    @test min_allocated(eltype_folds, batch, ps) == 0
end

# A bare `InPlaceBatchedFunction`: one output array per call and nothing else.
@testset "a single equation" begin
    f = build_nn_function(derivative(Jacobian(snn)), snn)
    # not a path #55 touched; these are floor checks, so the margin is the loose one
    @test min_allocated(f, sample, ps) <= 220      # measured 128 on 1.12
    @test min_allocated(f, batch, ps) <= 220       # measured 144 on 1.12
end

# An `EquationSetFunction`: the same, plus `split_result` putting the flat result back into the
# nesting of the parameters. This is the path issue #55 regressed on.
@testset "an equation set" begin
    f = build_nn_function(symbolic_parameter_gradient(c(snn.input, params(snn))[1], snn), snn)

    # single sample: `NeuralNetworkParameters.unflatten`, so the upstream half of the fix
    @test min_allocated(f, sample, ps) <= 700      # <= 560 measured, 1056 with #55 open
    # batch: `unflatten_batch`, so this package's half
    @test min_allocated(f, batch, ps) <= 2200      # <= 2048 measured, 2320 with #55 open

    # `split_result` on its own, on a result the kernel has already produced, so that a regression is
    # attributed to the splitting rather than to the kernel.
    @test min_allocated(split_result, f.layout, f.f(sample, ps)) <= 450   # <= 352, was 800
    @test min_allocated(split_result, f.layout, f.f(batch, ps)) <= 1300   # <= 1184, was 1424
end

# `map` drops to `Base`'s `Any32` fallback past 32 children, which returns a tuple with no concrete
# type — so before this walk stopped being a `map` a parameter set with more than 32 layers, or a
# layer with more than 32 entries, split through a type-unstable path. Nothing about it allocated
# differently enough for a ceiling above to notice, which is why it is asserted rather than measured.
#
# 128 and not the 40 this used to use, because there are now two cliffs to stay clear of and they are
# in opposite directions. `Any32` is one. The other is the `Base.tail` chain that replaced the `map`:
# it costs one specialisation per child over `O(k)`-long argument types, so inference on it grows as
# `k³`, and at 128 children compiling this walk took 1.68 s against 0.39 s for the `@generated` body
# that replaced it in 0.7.1 — 11.06 s against 1.36 s at the 369 of GMLDatasets' MNIST transformer.
# `scripts/batched_walk_cost.jl` is the harness for those figures and is where a width beyond what a
# test suite should pay for belongs. What is asserted here is what a test can assert without pinning a
# wall clock: that the result is still concretely typed, and that the file completes at a width where
# the chain was already a second and a half of compilation.
@testset "the batched walk stays inferable past 32 children" begin
    wide = NetworkParameters(NamedTuple{ntuple(i -> Symbol(:e, i), 128)}(ntuple(i -> [float(i)], 128)))
    _, layout = flatten(wide)
    out = rand(length(layout), 3)

    @test isconcretetype(only(Base.return_types(unflatten_batch, (
        typeof(layout), typeof(out)))))
    @test unflatten_batch(layout, out).e128 == out[128:128, :]
end
