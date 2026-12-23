"""
    min_allocated([n::Int = 5,] f, args...; kw...) -> Int

Return the minimum number of bytes allocated by `f(args...; kw...)` over `n` warm calls after one
unmeasured warm-up call.

Taking the minimum across several warm calls filters out stray runtime or cross-thread allocations
while still observing every allocation performed by `f`. The sample count `n` is positional so it
cannot collide with a keyword argument of `f`. Throws `ArgumentError` when `n < 1` before invoking
`f`.
"""
function min_allocated(n::Int, f::F, args...; kw...) where {F}
    n >= 1 || throw(ArgumentError("min_allocated requires n >= 1, got $n"))
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end

min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
