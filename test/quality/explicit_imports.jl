# ExplicitImports.jl import-hygiene checks. See https://github.com/JuliaTesting/ExplicitImports.jl.

using ExplicitImports
using SymbolicNeuralNetworks
using Test

# `NaNMath` is only referenced inside `RuntimeGeneratedFunction` bodies emitted by
# `Symbolics.build_function`, which static analysis cannot see.
const STALE_IMPORTS = (
    :NaNMath,                   # Symbolics (resolved at runtime by generated kernels)
)

# `Symbolics` 7.0.2 loads `NaNMath` with `using` rather than `import`, so `ExplicitImports`
# reports `NaNMath` as the owner of `Symbolics.NaNMath` at the compat floor.
const NON_OWNER_IMPORTS = (
    :NaNMath,                   # NaNMath (imported via Symbolics)
)

# Each name in an ignore tuple carries its owner in a comment.
const NON_PUBLIC_IMPORTS = (
    :AbstractExplicitLayer,     # AbstractNeuralNetworks
    :Architecture,              # AbstractNeuralNetworks
    :Model,                     # AbstractNeuralNetworks
    :UnknownArchitecture,       # AbstractNeuralNetworks
    :layers,                    # AbstractNeuralNetworks
    :model,                     # AbstractNeuralNetworks
    :_latexraw,                 # Latexify
    :LeafLayout,                # NeuralNetworkParameters
    :NestedLayout,              # NeuralNetworkParameters
    :ParametersLayout,          # NeuralNetworkParameters
    :TupleLayout,               # NeuralNetworkParameters
    :WrappedLayout,             # NeuralNetworkParameters
    :NaNMath                   # Symbolics
)

const NON_PUBLIC_QUALIFIED = (
    :AbstractExplicitLayer,     # AbstractNeuralNetworks
    :TanhActivation,            # AbstractNeuralNetworks
    :init,                      # RuntimeGeneratedFunctions (non-public before 0.5.21)
    :BasicSymbolic,             # SymbolicUtils (non-public on SymbolicUtils 4.4)
    :variables                 # Symbolics
)

test_explicit_imports(SymbolicNeuralNetworks;
    no_implicit_imports = false, # bare `using` of AbstractNeuralNetworks, LinearAlgebra, RuntimeGeneratedFunctions, Symbolics
    no_stale_explicit_imports = (; ignore = STALE_IMPORTS),
    all_explicit_imports_via_owners = (; ignore = NON_OWNER_IMPORTS),
    all_explicit_imports_are_public = (; ignore = NON_PUBLIC_IMPORTS),
    all_qualified_accesses_are_public = (; ignore = NON_PUBLIC_QUALIFIED))
