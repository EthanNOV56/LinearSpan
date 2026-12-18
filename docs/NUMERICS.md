# Numerical decisions and their tests

A numerical test should specify what quantity is bounded, in which coordinates,
and what the routine returns when the bound fails. The examples below explain
decisions in the [dense](developer/specifications/dense.md) and
[sparse](developer/specifications/sparse.md) solvers.

## QR and the distance to a column space

Consider a tall, full-column-rank design $A=QR$ with $Q^\top Q=I$. When
column equilibration is requested, $A$ here denotes the equilibrated design.
An unpivoted diagonal measures distance to the **preceding** columns only.
For example, take

$$
R=\begin{bmatrix}1&M\\0&1\end{bmatrix}.
$$

Both diagonals are 1. Selecting the larger column first gives a first pivot
of magnitude $\sqrt{1+M^2}$. The determinant has magnitude 1, so the second
pivot has magnitude $1/\sqrt{1+M^2}$. The pivot ratio is $1/(1+M^2)$.
For $M=1024$, tolerances $2^{-21}$ and $2^{-20}$ fall on opposite sides
of this ratio.

### When can an unpivoted factor be accepted?

Let $w_i=Q R^{-\top} e_i$. Then $A^\top w_i=e_i$ and $w_i$ belongs to the
column space of $A$. The part of column $a_i$ orthogonal to **all** other
columns is $w_i/\|w_i\|_2^2$. Its norm is

$$
\delta_i = \frac{1}{\|e_i^\top R^{-1}\|_2}.
$$

Projecting onto a subset of those columns can only increase the remaining
distance. Every pivot therefore has magnitude at least $\min_i\delta_i$,
and at most $C=\max_j\|R_{:,j}\|_2$. In exact arithmetic, any upper bounds
$d_i\ge\|e_i^\top R^{-1}\|_2$ satisfying
$\tau C\max_i d_i < 1$ suffice to keep every pivot above the relative
cutoff $\tau$ in any order.

[The fast path](../crates/linearspan-dense/src/qr/factor.rs) first checks
the diagonal spread. For positive tolerance it then bounds row 1-norms
by taking absolute values in $R R^{-1}=I$ and substituting backwards.

$$
d_i = \frac{1+\sum_{j>i}|R_{ij}|d_j}{|R_{ii}|}.
$$

This costs $O(p^2)$ work and $O(p)$ scratch for $p$ columns. It can be
pessimistic. A unit upper triangle filled with ones has a bidiagonal inverse,
yet the recurrence gives $d_1=2^{p-1}$. For larger problems a second pass
retains cancellation inside diagonal blocks. For a block $J$ with diagonal
$D=R_{J,J}$ and trailing columns $K$, the elementwise bound is

$$
d_J = |D^{-1}|\left(\mathbf 1 + |R_{J,K}|d_K\right).
$$

One triangular solve per local coordinate supplies the columns of $D^{-1}$
without storing a full inverse. The implementation uses a factor of ten
as rounding headroom. These floating-point estimates guide dispatch.
They do not constitute interval bounds on the exact input. An inconclusive
estimate triggers column pivoting. Only the resulting diagonal threshold
determines rank. Column-pivoted QR and singular-value thresholding can
report different numerical ranks. Use `ThinSvd` for spectral truncation.

### An identity reflector still changes the active rows

At step $j$, after transforming column $c$, its active squared norm drops
by $|R_{jc}|^2$ because row $j$ leaves the trailing subproblem. This also
holds for an identity reflector. Near cancellation, recompute the norm
from the remaining entries. In

$$
A=\begin{bmatrix}10&9&0\\0&0&1\\0&0&0\end{bmatrix},
\qquad b=(10,2,0)^\top,
$$

the two remaining norms change from $(9,1)$ to $(0,1)$. Both `ColPivQr`
and `orthonormal_basis` retain two directions. The basic solution is
$(1,0,2)^\top$ and the leverage diagonal is $(1,1,0)^\top$.

### What does `xtx_pinv` return?

Let $S$ select the independent columns in their pivot order, $B=AS$,
and $H=A^\top A$. [The QR solve](../crates/linearspan-dense/src/qr/solve.rs)
returns $G=S(B^\top B)^{-1}S^\top$. For an exactly rank-deficient design
with $\operatorname{col}(A)=\operatorname{col}(B)$, $A G A^\top$ is the
orthogonal projector onto that column space. Consequently $H G H=H$.
For the matrix above, $G=\operatorname{diag}(0.01,0,1)$. The product $HG$
is asymmetric, so this generalized inverse differs from the Moore–Penrose
inverse. Use `ThinSvd::solve_ls` for a minimum-norm fit.

## Separate the input polynomial from its rounded design

Write $r=y-A\beta$ for the residual of a full-column-rank least-squares
fit. Differentiating $A^\top r=0$ with respect to $A$ and $y$ gives

$$
d\beta=A^+(dy-dA\,\beta)+(A^\top A)^{-1}dA^\top r.
$$

A perturbation in the powers of a Vandermonde design can change the fitted
coefficients even if a solver returns the exact optimum for its input.
The [Filip check](../tools/scipy_oracles.py) solves three rational problems
using the short decimal observations, binary64 observations with exact
powers, and the actual binary64 powers supplied to Rust. Rational arithmetic
avoids rounding in the small normal equations. The check independently
requires every coordinate of $A^\top r$ to vanish exactly. Compare solver
coefficients both to the certificate and to the last rational fit. Input
and solver errors can partially cancel.

## Weighted projections and zero-weight observations

Let $x=(2^{1023},2^{-52})^\top$ and $W=\operatorname{diag}(0,2^{1022})$.
Dividing by the largest entry rounds the second entry to zero. Yet
$\|x\|_W=2^{459}$ and the unit direction $(2^{564},2^{-511})^\top$
is representable. A zero weight excludes a row from the fit while leaving
its predicted value relevant. For $y=(0,2^{-52})^\top$ the residual is
$(-2^{1023},0)^\top$.

The [weighted basis](../crates/linearspan-dense/src/qr/weighted.rs) keeps
extreme products in binary exponent windows. For a single ray $q$, write
$D=q^\top Wq$ and $S=q^\top Wy$. Form $(D y_i-S q_i)/D$ with the low
parts of both inner products intact. Computing $S/D$ first can destroy
a tiny residual. Since $P=q q^\top W/D$ satisfies $P^2=P$, one rational
projection already represents $(I-P)^2$. Reapplying a correction after
rounding can change rows of zero weight without feedback into the next fit.

## PCG must check the result the caller receives

For a positive power of two $s$, solving $Ay=b/s$ yields $x=sy$. In exact
arithmetic the two relative residuals coincide. Put $u=2^{-1074}$,
$A=[2]$ and $b=[3u]$. The mathematical solution $1.5u$ rounds to $2u$
in binary64. Even if the scaled residual is zero, the returned residual
ratio is $|3u-4u|/(3u)=1/3$.

[Jacobi-PCG](../crates/linearspan-sparse/src/pcg.rs) measures the RHS norm
after scaling. If unscaling changes the iterate, it evaluates the residual
again using the stored solution $\widehat x$ in scaled coordinates,

$$
\frac{\|b/s - A(\widehat x/s)\|_2}{\|b/s\|_2}.
$$

A miss returns `Error::NumericalInstability`. The comparison rescales a
subnormal tolerance product before multiplying. This avoids accepting a
residual merely because a threshold rounded up. The true residual here is
a freshly computed matrix-vector product in working precision.

## Discrete Lyapunov doubling and symmetry

For $X=AXA^\top+Q$, start with $F_0=A$, $X_0=Q$. At step $j$,

$$
F_j=A^{2^j},\qquad
X_j=\sum_{i=0}^{2^j-1} A^i Q (A^\top)^i .
$$

Thus $F_j X_j F_j^\top$ supplies exactly the next $2^j$ terms. Square $F_j$
and add that update to $X_j$. For $\rho(A)<1$ the power tends to zero.
A small update alone can also occur for $Q=0$ and an unstable $A$.
[The solver](../crates/linearspan-dense/src/matrix_eq.rs) checks the power
and the update before writing output.

For nonzero $Q$, the symmetry test divides each absolute off-diagonal
difference by $\|Q\|_F$. An absolute floor of 1 on the denominator would
misclassify $10^{-200} e_1 e_2^\top$ as symmetric. With $A=0$, the correct
answer is $X=Q$. Averaging the two off-diagonal entries would create a
relative Frobenius error of $1/\sqrt{2}$.

## Spectra and residuals

Eigenvectors in a repeated eigenspace can rotate. Singular vectors can
change signs in pairs. The [NumPy/SciPy checks](../tools/scipy_oracles.py)
compare spectra, relative reconstruction error, and the absolute Frobenius
norm of each orthogonality defect on repeated and clustered cases. For
instance, dividing $\|Q^\top Q-I\|_F$ by $\|I\|_F=\sqrt n$ would relax a
fixed absolute threshold as dimension grows.

For a nonsingular linear system, $\widehat x-x=A^{-1}(A\widehat x-b)$.
This gives the forward error bound
$\|\widehat x-x\|_2/\|x\|_2 \le \kappa_2(A)\|A\widehat x-b\|_2/\|b\|_2$
for $b\ne0$. A small residual can coexist with inaccurate coefficients
on ill-conditioned data. [NIST regression checks](../crates/linearspan-bench/src/nist.rs)
therefore score coefficients independently.

### A nonzero mode can round to zero

For $A=\left[\begin{smallmatrix}a&b\\b&a\end{smallmatrix}\right]$, $b\ne0$,
the vector $(1,\operatorname{sign}(b))^\top/\sqrt{2}$ has Rayleigh
quotient $a+|b|$. Check the eigenpair residual and reconstruction since a
sorted spectrum alone would miss swapped vectors for negative $b$.

Let $u=2^{-1074}$. The smaller eigenvalue of
$u\left[\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right]$
is $(3-\sqrt{5})u/2$. It is positive but rounds to zero. Changing the last
diagonal to zero gives $(1-\sqrt{2})u$, which rounds to negative zero and
can evade a check for negative eigenvalues.

If a computed nonzero would become zero on restoring units, the
[rank check](../crates/linearspan-dense/src/spectral_rank.rs) asks whether
the original binary64 matrix has rank above the surviving count $r$. Work
with the integer matrix obtained by dividing by $u$, or the sum with its
transpose for symmetric problems. A nonzero minor of order $r+1$ modulo
any odd prime proves a direction was lost. A zero residue alone is
inconclusive. If all such minors vanish modulo distinct primes whose
product exceeds their Hadamard bound, they vanish over the integers.
This rare path can require several elimination passes. It cannot diagnose
a mode that disappeared earlier during reduction.

## Symbolic fill belongs to an ordering

Eliminating vertex $v$ joins every pair of remaining neighbors. Its column
contributes one diagonal plus the number of these neighbors to the symbolic
Cholesky factor. In a six-vertex star, eliminating the center first produces
$6+5+4+3+2+1=21$ entries. Eliminating the leaves first produces
$5\cdot2+1=11$. The [independent graph test](../crates/linearspan-sparse/tests/amd_symbolic.rs)
checks the count for the actual permutation against explicit elimination.
A different solver's ordering requires its own bound.

For example, build an upper KKT pattern with $4k$ primal and $7k$ dual
vertices and a full diagonal. The seven dual blocks use the primal-block
bit masks `[3,15,15,12,7,3,12]`. Each set bit adds all $k^2$ edges between
the two blocks. For $k=12$, the AMD 0.2.2 permutation in the
[reference workload](../crates/linearspan-bench/src/kkt.rs) requires 4,062
strict entries. On the same input another order used 3,918 strict entries,
or 4,050 with the diagonal. Even including that diagonal would underestimate
the reference requirement. Applying the inverse permutation instead gives
4,241 strict entries.

Use `strict_lnz_for_order` on the assembled matrix and actual ordering.
For $n$ vertices and $F$ strict entries the three CSC arrays occupy
$(n+1+F)\operatorname{sizeof}(\text{usize})+F\operatorname{sizeof}(f64)$
bytes of logical payload. On a 64-bit target this example needs 66,056 bytes.
The full solver also stores a diagonal, permutations, matrix copies and
work arrays. Payload size alone cannot certify peak memory.
