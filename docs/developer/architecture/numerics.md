# Numerical decisions and their tests

[Developer guide](../README.md) · [Architecture](overview.md) · [Accuracy measurements](../verification/benchmarks.md#numerical-checks)

A numerical test should specify what quantity is bounded, in which coordinates,
and what the routine returns when the bound fails. The examples below explain
decisions in the [BLAS kernels](../specifications/blas.md), [dense](../specifications/dense.md) and
[sparse](../specifications/sparse.md) solvers.

## When a long dot product needs an exact sum

The public [dot product](../../../crates/linearspan-blas/src/blas1.rs)
uses four ordered FMA chains below 512 terms. For longer inputs, define

$$
S=\sum_i a_i b_i,\qquad M=\sum_i|a_i b_i|.
$$

A small $|S|$ compared with $M$ indicates cancellation. Estimate both in
one pass. Within each block of up to 512 terms, term $i$ updates lane
$i\bmod16$. The signed sum uses FMA. The magnitude sum adds the absolute
value of each rounded product. For each $j=0,1,2,3$, form
$t_j=(v_j+v_{j+4})+(v_{j+8}+v_{j+12})$, then add
$(t_0+t_1)+(t_2+t_3)$. Reduce blocks in adjacent pairs, carrying an
unpaired final block to the next level. The stack stores one completed
subtree per set bit of the block count. The block boundaries depend
only on the index in the slice.

Assume round to nearest, ties to even, and gradual underflow. Let
$u=2^{-53}$. A slice of binary64 numbers occupies at most
`isize::MAX` bytes, so there are fewer than $2^{60}$ terms and at most
$2^{51}$ blocks on 64-bit targets. A term participates in at most 32
roundings within a lane, four in the lane merge and 51 in the block
tree. The separate multiplication for $M$ counts because the first
addition to zero is exact. For a finite reduction,
$(1+u)^{87}-1<96u$. An addition of two binary64 values whose sum lies
in the subnormal range is exact. Each multiplication or FMA can add
an absolute underflow error of at most $2^{-1075}$. Propagated through
the remaining additions, these errors sum to less than $2^{-1014}$.
Consequently both $|\widehat S-S|$ and $|\widehat M-M|$ are bounded by

$$
96u M + 2^{-1014}.
$$

Accept a nonzero estimate only for $2^{-900}\le D=|\widehat S|\le 2^{960}$
and $\widehat M\le\operatorname{RN}(65535D)$. The comparison itself
stays in range. The two bounds imply

$$
\frac{M}{D}\le\frac{65535(1+u)+2^{-114}}{1-96u}<65535.5,\qquad
\frac{|\widehat S-S|}{D}<2^{-30}.
$$

Thus $S\ne0$, $M/|S|<65536$, and substituting this last bound back into
the error estimate gives $|\widehat S-S|/|S|<2^{-30}$. This conservative
bound covers accepted long sums. It does not promise correct rounding.

If both estimates vanish, check that every pair contains an actual
zero. For instance, two products of $2^{-1074}$ by $1/2$ both round to
zero individually but their exact sum is $2^{-1074}$. For any unresolved
case, check the operands in argument order and sum the original products
exactly before one final rounding. The retry reports a numerical error
on overflow or if a nonzero exact sum rounds to zero.

The ordered solver reductions keep their own four-chain arithmetic.
In particular the result of a rank screen or a PCG step must not
depend on whether the vector crosses the public block threshold.

## A rounding test for four independent norm accumulators

A QR pivot may depend on the last bit of a column norm. For ordinary
scales the [norm kernel](../../../crates/linearspan-core/src/norm.rs) forms
four compensated sums of squares. A rounding check decides whether to
keep their merge or repeat the original serial sum.

Let $S$ be the exact sum of the **rounded** nonnegative squares,
$u=2^{-53}$, $d=n+8$ and $\gamma=du/(1-du)$. Along any path there are
at most $d$ additions, including the merge. For the admitted vector
lengths, $\gamma < d\,2^{-52}$. The absolute errors of the main additions
sum to at most $\gamma S$. Ordering each pair by magnitude lets FastTwoSum
recover each error exactly. Accumulating these errors in a second sum
leaves an error bounded by $\gamma^2 S$ before the final rounding.
This bound holds for either reduction order.

Let $q$ be the merged rounded sum and $e$ its last addition's exact
remainder. The distance to the nearer rounding boundary is at least
half the smaller adjacent spacing of $q$ minus $|e|$. The implementation
accepts $q$ only when this distance exceeds $8(d\,2^{-52})^2q$.
That covers the uncertainty of both orders. A possible tie replays the
serial calculation. This preserves the serial result at ordinary scales.
Rounding the individual squares can still change the last bit of the norm.

### Grouping short sums without moving the last bit

For 8 to 64 inputs, skip leading signed zeros and try two independent
sums of squares. Either of two tests can show that their combination
agrees bit for bit with the serial compensated sum.

**An upper bound from the bits.** Round the first nonzero biased exponent
down to a multiple $M$ of 64. Take the bitwise OR of the input encodings.
Its exponent $E$ bounds every biased exponent from above. Its fraction
has $t$ trailing zeros, shared by every significand, with $0\le t\le52$.
This test requires $576\le M<1472$ and $E+30\le M+t$.

Then $E\le M+22$, so the high five exponent bits match those of $M$.
An input missing any of these set bits has exponent at most $E-64\le M-42$.
All remaining terms, including the first, have exponents in $[M,M+22]$.
They are integer multiples of $U=2^{M+t-1075}$, with coefficients smaller
in magnitude than $2^{53-t+E-M}\le2^{23}$. Even 64 squared coefficients
sum to less than $2^{52}$ and $U^2\ge2^{-938}$. Every sum of these
larger squares is exact.

Each smaller square rounds to at most $T=2^{2M-2128}$. By monotonicity
a group of $k$ such terms sums to at most $kT$, an exact bound. The first
large square is at least $2^{82}T$, so even $64T$ cannot change the
rounded sum once a large square is present. The serial method starts
with a large square. Only small squares enter its correction, which is
also bounded by $64T$. Thus the two orders agree before the square root.

**A lower bound from the bits.** Subtract one from each bit pattern
and take their AND, ignoring the sign. Both signed zeros contribute
63 ones. This is also the complement of the OR of the wrapping negatives.
Let $L$ be the resulting biased exponent and $t$ the number of trailing
ones in the 52 fraction bits. The original exponent of each nonzero
input is at least $L$ and its significand has at least $t$ trailing
zeros. For $573<L<2047$ every finite nonzero input is normal and a
multiple of $U=2^{L+t-1075}$. Its square cannot underflow.

Accept the grouped result $Y$ in this test only if $Y<2^{900}$ and
$Y<2^{53} U^2$. In units of $U^2$, every integer below $2^{53}$ is
exactly representable in the admitted range. A first product or sum
reaching the boundary cannot round below that power of two. No later
addition can decrease it, since all terms are nonnegative. The strict
bound on the rounded result therefore proves exactness of every
intermediate. For a nonzero finite result with biased exponent $H$,
the second test is just $H<2(L+t)-1074$.

When exactness is uncertain, retain serial compensation. Once a
magnitude above $2^{-450}$ is known, the uncorrected running sum can
also certify the upper limit on the inputs. A square of magnitude at
least $2^{900}$ would force the sum to reach that limit. Several
smaller squares can reach it too, so check the inputs in that case.
Extreme or non-finite inputs go back to the original peak search.

## Rounding norms at extreme scales

When the largest magnitude is at most $2^{-450}$ or at least $2^{450}$,
`l2_norm` and `frobenius_norm` decide which way to round the square
root using integer comparisons. In units of $\mu=2^{-1074}$, compare
$(h,2^{15})$ with $(h,2^{15},1)$ for $h=2^{30}$. The squared midpoint
$(h+1/2)^2=h^2+h+1/4$ lies strictly between the two squared lengths.
The results must differ by $\mu$. Rounding the sum to binary64 before
taking the square root can lose that last unit.

Let $U$ be the spacing at the largest input magnitude. The
[integer kernel](../../../crates/linearspan-core/src/exact.rs) sums
$s=\sum_i \lfloor (x_i/U)^2\rfloor$ in blocks of at most $2^{20}$ entries.
Each term is below $2^{106}$, so a block fits in 128 bits. For $k$ entries
the exact squared length lies in $[s,s+k)$. If all are multiples of $U$,
it equals $s$.

To make room for another block, double the unit when the running sum
reaches $2^{125}$. Replacing $s$ by $\lfloor s/4\rfloor$ in these new
squared units leaves an error below $(k+3)/4\le k$. Apply the same
rule to incoming blocks. Thus the final interval still has width $n$.
After a change of unit the lower bound is at least $2^{123}$, so for
$n<2^{52}$ the interval cannot span two consecutive squared midpoints.
Check the approximate root by squaring its integer part. Accept a
rounded result if the bounds determine which side of a midpoint
contains the sum or if an exact tie can be rounded to even.

For ambiguous intervals or $n\ge 2^{52}$, form the exact integer
$S=\sum_i (x_i/\mu)^2$. Every term is below $2^{4196}$ and 67 words
of 64 bits suffice even for $2^{64}$ terms. For nonzero $S$ the output
spacing is $2^k\mu$, where $k=\max(0,\lfloor(\log_2 S)/2\rfloor-52)$.
Put $q=\lfloor S/2^{2k}\rfloor$ and $r=\lfloor\sqrt q\rfloor$.
Comparing $q-r^2$ with $r$ decides rounding unless they are equal.
In that case compare the discarded fraction to $1/4$ and break exact
ties using the parity of $r$. The same comparison handles the overflow
threshold `f64::MAX` plus $2^{970}$.

A zero stride in a matrix view repeats an entire row or column. Check
the logical element count before computing indices. Accumulate the
squares of one copy and multiply the integer sum by the repetition
count before taking the square root. For $h=2^{30}$, a view of a single
$\mu$ repeated $h^2+h$ times has norm $h\mu$ after rounding. Adding one
copy changes the result to $(h+1)\mu$. Converting either count to
binary64 would give the same value.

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

[The fast path](../../../crates/linearspan-dense/src/qr/factor.rs) checks
the diagonal spread as it proceeds. After a panel leaves $r$ active
rows, a trailing column $u$ can contribute at most
$\|u\|_2\le\sqrt r\,\|u\|_\infty$ to its future diagonal in exact arithmetic.
If this bound is at most half the fast path's current minimum acceptable
pivot, restart with column pivoting immediately. This shortcut only
rejects the trial. The pivoted factorization decides the numerical rank.

For a completed trial and positive tolerance the solver bounds row 1-norms
by taking absolute values in $R R^{-1}=I$ and substituting backwards.

$$
d_i = \frac{1+\sum_{j>i}|R_{ij}|d_j}{|R_{ii}|}.
$$

This costs $O(p^2)$ work and $O(p)$ scratch for $p$ columns. It can be
pessimistic. A unit upper triangle filled with ones has a bidiagonal inverse,
yet the recurrence gives $d_1=2^{p-1}$.

For [short panels](../../../crates/linearspan-dense/src/qr/compact.rs)
let $h=\min_i|R_{ii}|$. If $p\le16$ and every entry is bounded by $2h$,
a column update increases the largest pending numerator $B$ to at most
$B+2h(B/h)=3B$ in exact arithmetic. Allow a factor of four per step
and two for the final division. At most 15 steps give
$d_i<2^{31}/h$. Each column norm is at most $8h$ before rounding.
Including the factor of ten, the margin is below $2^7\tau h$ for
relative tolerance $\tau$. Thus the product is below $1/2$ when
$\tau\le2^{-39}$. Range checks protect the norms, divisions and margin.
If any condition fails, compute the original bound by substitution.

For larger problems a second pass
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

### Keep the response in range when columns have different scales

Take $A=\operatorname{diag}(10^{300},10^{-300})$ and
$b=(10^{300},10^{-300})^\top$. The exact solution is $(1,1)^\top$.
Giving the largest entry of $b$ 223 bits of headroom can erase the second
component. In this example the resulting solution $(1,0)^\top$ has a
relative residual too small to represent in binary64.

The [QR solvers](../../../crates/linearspan-dense/src/qr/solve.rs) choose a
separate shift for each right-hand side. If a downward shift could produce
subnormals, an equilibrated solve checks that scaling every entry back
recovers its original value. The smallest entry alone is insufficient.
An even significand can survive a shift that rounds a larger odd one.
If the check fails, the solver leaves that column unshifted.

For [small QR](../../../crates/linearspan-dense/src/qr_small/panel.rs), a
coefficient is $x=2^s y/d$ with $1\le d\le 2\sqrt m$ for $m$ rows.
Dividing before restoring the exponent can round twice. For example,
$\operatorname{nextUp}(2)/(1.5\cdot2^{1023})$ rounds to
$3\,002\,399\,751\,580\,331$ units of $2^{-1074}$. Dividing by 1.5
first gives one extra unit. Small QR forms the numerator first. If it would
overflow or become subnormal, shifting both operands by 64 bits keeps them
normal whenever the final quotient can round to a finite nonzero value.
The last division then rounds directly to the result's scale.

### When column scaling erases an equation

Let $h=2^{900}$ and $t=2^{-200}$. Consider

$$
A=\begin{bmatrix}h&0\\t&t\end{bmatrix},\qquad b=(h,t)^\top.
$$

The solution is $(1,0)^\top$. Dividing the first column by $h$ makes
$t/h=2^{-1100}$ round to zero. Solving those rounded equations gives
$(1,1)^\top$. Even the relative residual in the original coordinates
rounds to zero. Check the second coefficient directly.

The [equilibrated solvers](../../../crates/linearspan-dense/src/qr/wide.rs)
keep the original design when a nonzero entry scales to $2^{-1022}$ or
below. A representable subnormal entry can disappear when forming the
Householder tail. Rank and pivot selection still use the scaled factor.
Only the selected columns participate in the following calculation.

For one or two columns, evaluate the Gram determinants as sums of products
of exact dot product expansions. The determinant of two columns $p,q$ is
$(p^\top p)(q^\top q)-(p^\top q)^2$. Rounding these dot products before
the subtraction can lose the sign. To round a coefficient $N/D$, where
$D>0$, compare $2|N|$ with $D(u+v)$ for adjacent candidates $u,v$.
This comparison also works at half the smallest subnormal and at the
overflow threshold.

For more columns write $A$ in pivot order, with scale matrix $D$ and
$AD^{-1}\approx QR$. Each correction uses

$$
R^\top z=D^{-1}A^\top(b-Ax),\qquad Ry=z,\qquad \Delta x=D^{-1}y.
$$

Compute each projected residual from the original input products. An
intermediate residual vector stored in binary64 could lose an entire row.
Keep previous corrections as separate terms and compare the largest scaled
change with the smallest nonzero scaled coefficient. A small relative
change in one large coefficient can still dominate a smaller one.

A zero coefficient needs separate care. Powers of two turn the input
columns and response into integers. For square systems row scaling also
preserves the answer. Write $G$ for the resulting square matrix or, in
least squares, the integer Gram matrix. Cramer's rule gives an integer
numerator. Hadamard bounds on the determinant and cofactors bound that
numerator using the current estimate and the unsolved residual. An upper
bound below one proves it is zero. The same reasoning resolves ambiguous
rounding at the limits of binary64. A rounded candidate can also be
accepted when its original projected residual vanishes exactly.
If refinement has not converged after 128 steps, the solve returns
`Error::NumericalInstability`. Scratch is reused across right-hand sides.

The [regressions](../../../crates/linearspan-dense/tests/equilibrated_solve.rs)
cover a response orthogonal to the rounded design, a nontrivial pivot
permutation and an answer controlled by the rounding tail of $1/3$.

### Pivoting with a deferred trailing update

The [pivoted panel](../../../crates/linearspan-dense/src/qr/factor.rs) represents
the active matrix as $C=A-VF^\top$. A pivot exchange must also exchange the
corresponding rows of $F$. After bringing the chosen column up to date,
form $H=I-\tau vv^\top$. Then

$$
HC=A-[V\;\;v][F\;\;f]^\top,\qquad
f=\tau(A^\top v-F(V^\top v)).
$$

The first active row of $HC$ is enough to update the remaining column
norms. If a downdate loses too much relative accuracy, first apply the
deferred matrix product to the entire tail. Recompute the affected norms
from these updated columns **before** choosing the next pivot. An identity
reflector contributes a zero column to $F$ and still removes one row.
At zero rank tolerance or extreme scales the direct update avoids
rounding an additional product before cancellation.

### What does `xtx_pinv` return?

Let $S$ select the independent columns in their pivot order, $B=AS$,
and $H=A^\top A$. [The QR solve](../../../crates/linearspan-dense/src/qr/solve.rs)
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
The [Filip check](../../../tools/oracles/scipy_oracles.py) solves three rational problems
using the short decimal observations, binary64 observations with exact
powers, and the actual binary64 powers supplied to Rust. Rational arithmetic
avoids rounding in the small normal equations. The check independently
requires every coordinate of $A^\top r$ to vanish exactly. Compare solver
coefficients both to the certificate and to the last rational fit. Input
and solver errors can partially cancel.

### Recovering the coefficients of the original polynomial

If the observations are available, form $z=(x-\mu)/s$ **before** taking
powers. For Filip the resulting matrix has condition number $1.15\times
10^4$, compared with $1.77\times10^{15}$ for the original powers.
Solve in $z$ and evaluate predictions in that basis. The response and its
residual standard deviation stay in the original units.

To report the coefficients in $x$, start with $q=0$ and process the fitted
coefficients $b_j$ from highest to lowest degree. The Horner step
$q(x)\leftarrow b_j+(x-\mu)q(x)/s$ gives

$$
q'_0=b_j-(\mu/s)q_0,\qquad q'_k=(q_{k-1}-\mu q_k)/s,\quad k>0.
$$

Update in descending order of $k$. The [Rust benchmark](../../../crates/linearspan-bench/src/nist.rs)
requires 12 certified digits for each transformed coefficient and the
centered residual standard deviation. The rational check also requires
14 digits against an independent binomial expansion of the *same* rounded
$b_j,\mu,s$. The change of basis itself can amplify errors for other data.
For Filip the Rust coefficients agree with the certificate to 13.88 digits.
Solving the original rounded matrix exactly gives 7.63 certified digits.
These figures quantify two different design matrices.

### A correction when the observation noise dominates

Let $z=(-1,0,1)^\top$, $h=2^{-32}$, $A=[\mathbf{1},\mathbf{1}+hz]$
and $b=A(3,-1)^\top+(1,-2,1)^\top$. Both columns are orthogonal to
the noise. The least-squares solution is exactly $(3,-1)^\top$.
The best squared residual is 6. Perturbing the coefficients by
$(1,-1)^\top$ adds only $2h^2$ to that value, too little to change
the rounded sum. A test comparing two binary64 costs can miss a
whole unit of coefficient error.

[Refined SVD](../../../crates/linearspan-dense/src/svd/refine.rs) starts from
the usual solution. For full column rank the exact correction satisfies
$A^\top A\,\delta=A^\top r$, where $r=b-Ax$. Compute the gradient from
the input, then apply $V\Sigma^{-2}V^\top$ using the factor. Forming
$A^\top A$ in binary64 would round away the $2h^2$ in its last diagonal.
Keep a high and low part for both the residual and gradient. Accumulate
each product with its FMA rounding error when both parts are representable.

For a **rounded** candidate $x'$ calculate $t=Ax'-Ax$ directly. Accept the
update only when the following difference is reliably positive.

$$
\|r\|^2-\|r-t\|^2 = 2r^\top t-t^\top t.
$$

The right side shrinks with the step. Its rounding uncertainty depends on
$\sum_i (|r_i t_i|+t_i^2)$ instead of $\|r\|^2$. The implementation uses
two-part values and a conservative margin of $64u^2$ times the corresponding
high-part sum, with $u=2^{-53}$. It drops an optional step when product or
scaling bounds cannot guarantee the precision needed. Four attempts bound
the cost. A truncated or wide fit retains the original minimum-norm solution.

The [regression](../../../crates/linearspan-dense/tests/spectral_regressions.rs)
varies $h$ and the scales of different right-hand sides. The
[rational checker](../../../tools/oracles/scipy_oracles.py) requires a nonincreasing
exact squared residual and at least twelve coefficient digits against
the exact minimum for all six rounded NIST designs. The decimal certificates
remain a separate check.

## Weighted projections and zero-weight observations

Let $x=(2^{1023},2^{-52})^\top$ and $W=\operatorname{diag}(0,2^{1022})$.
Dividing by the largest entry rounds the second entry to zero. Yet
$\|x\|_W=2^{459}$ and the unit direction $(2^{564},2^{-511})^\top$
is representable. A zero weight excludes a row from the fit while leaving
its predicted value relevant. For $y=(0,2^{-52})^\top$ the residual is
$(-2^{1023},0)^\top$.

The [weighted basis](../../../crates/linearspan-dense/src/qr/weighted.rs) keeps
extreme products in binary exponent windows. For a single ray $q$, write
$D=q^\top Wq$ and $S=q^\top Wy$. Form $(D y_i-S q_i)/D$ with the low
parts of both inner products intact. Computing $S/D$ first can destroy
a tiny residual. Since $P=q q^\top W/D$ satisfies $P^2=P$, one rational
projection already represents $(I-P)^2$. Reapplying a correction after
rounding can change rows of zero weight without feedback into the next fit.

## How much of a product must survive?

In $v^\top M v$ a single diagonal term with $v=2^{-600}$ and $M=2^{800}$
equals $2^{-400}$. Squaring first returns zero. In $X^\top W X$ even a
permutation of the columns can expose a different intermediate overflow.
For nonzero factors in $[2^{-280},2^{280})$ in magnitude, a triple product's
lowest bit is at least $-996$ and even $2^{64}$ terms have absolute sum
below $2^{904}$. We keep the ordinary reduction for that range. This
bound protects exponents and does not bound relative cancellation error.

Outside that range the [product kernels](../../../crates/linearspan-blas/src/products.rs)
use a fixed-size [integer sum](../../../crates/linearspan-core/src/exact.rs).
A binary64 value is an integer of fewer than $2^{2098}$ units of $2^{-1074}$.
A triple product therefore takes at most $3\cdot2098$ bits in units of
$2^{-3222}$. With 64 carry bits, 100 64-bit words per sign suffice.
Subtract the two unsigned sums before rounding. A direct result uses a
single round-to-nearest, ties-to-even step, including at the subnormal
boundary. A scaled result retains a separate exponent, so even a determinant
larger than the largest floating-point value can participate in a ratio.

## When does a common exponent suffice for a solve?

For each nonzero right-hand side entry $b_i$, let $h_i$ and $l_i$ be the
exponents of its highest and lowest set bits. Let $r_i$ be its row scaling
exponent. A common integer shift $s$ preserves every input bit exactly when

$$
-1074 - \min_i(l_i+r_i) \le s \le 1023 - \max_i(h_i+r_i).
$$

Even a feasible shift leaves the triangular solves to check. Consider a
lower bidiagonal matrix with diagonal $(2^{-1000},1,1,1,1)$ and subdiagonal
$t=2^{-300}$. Its first inverse column begins with $2^{1000}$ and ends with
$2^{1000}(-t)^4=2^{-200}$. Forming $t^4$ before restoring the scale gives
zero. A separate risk is cancellation. For $h=2^{301}$ and $b=2^{-20}$,
the update $(b-h)+h$ can return zero even though each input fits exactly.

[Equilibrated LU and Cholesky](../../../crates/linearspan-dense/src/equilibration.rs)
use the original divisors for a diagonal system with no applied jitter.
For coupled systems, the usual solve centers the scaled inputs. A span of
at least 53 binary exponents or a nonzero factor magnitude outside
$[2^{-224},2^{224})$ triggers separate exponents per row. After each
triangular pass, any nonzero magnitude outside $[2^{-448},2^{448})$
triggers a retry from the original right-hand side. Checking both passes
matters because the second can hide a small intermediate value.

The fallback [accumulates](../../../crates/linearspan-dense/src/scaled.rs)
the right-hand side and all products in a row together. It keeps the
exponent separate until the final output. Divisions and solved components
still round. The thresholds protect range and catch common cancellation
patterns without certifying forward accuracy. For more than 128 rows the
factor reserves 16 bytes per row for this path. Concurrent fallback solves
on one factor share that storage. Ordinary solves need no lock.

Matrix scaling must also preserve bits when a rounded subnormal becomes
the smallest normal. Halving the predecessor of $2^{-1021}$ rounds to
$2^{-1022}$ and loses the low bit. The [regression tests](../../../crates/linearspan-dense/tests/equilibrated_solve.rs)
cover this boundary, a cyclic row permutation and equality between a
unit-vector solve and the corresponding inverse column on the chain above.

## When can LU predict a row permutation?

Suppose a row permutation makes every column strictly diagonally dominant.
Write $d_j(A)=|a_{jj}|-\sum_{i\ne j}|a_{ij}|$. The first pivot is unique.
After its elimination the Schur complement has entries
$s_{ij}=a_{ij}-a_{i1}a_{1j}/a_{11}$ for $i,j>1$. Keeping the original
indices, the triangle inequality gives

$$
d_j(S)\ \ge\ d_j(A)+|a_{1j}|
\left(1-\frac{\sum_{i>1}|a_{i1}|}{|a_{11}|}\right)>0.
$$

Induction predicts every pivot in exact arithmetic. A candidate row has
more than half the column's absolute sum. The [owned LU
copy](../../../crates/linearspan-dense/src/lu/ordering.rs) can put those
rows in order once if they form a permutation. The sum is rounded, so
the factorization checks for a unique finite maximum at each step. A tie
requires the original row order to preserve the first-maximum rule.

Even exact dominance can be lost during floating-point elimination.
Let $h=2^{-1074}$ and consider a leading block

$$
\begin{pmatrix}
1&0&0&0&2h\\
-0.3&1&0&0&0\\
-0.3&0&1&0&0\\
-0.3&0&0&1&0\\
0&0.6&0.6&0.6&3h
\end{pmatrix}.
$$

In real arithmetic the last pivot is $1.92h$. In binary64 three entries
in the last column round from about $0.6h$ to $h$. The three updates
then take $3h$ through $2h$ and $h$ to zero. The
[regression](../../../crates/linearspan-dense/src/lu/update_tests.rs)
permutes these rows and checks that the trial restarts and returns the
same singularity diagnostic as ordinary partial pivoting. A computed
zero pivot alone cannot certify exact rank.

### Sharing the updates of two pivots

Within a panel the second pivot depends only on the updated second
column. Let $l$ contain the first multipliers and let $P$ exchange the
second pivot row with its chosen successor. For a later column $c$
with top entry $u$, $P(c-lu)=Pc-(Pl)u$ on the remaining rows. Move
the old entries and their multipliers together. The two updates can
then share a pass as long as each subtraction keeps its original
rounding order. Moving just $c$ would apply the wrong multipliers.
The [panel code](../../../crates/linearspan-dense/src/lu.rs) also
preserves the first maximum on ties.

### When can an LU update wait?

A successful permutation trial never swaps two rows during elimination. Once panel
$p$ is factored, its multipliers remain fixed. For any later column
group $J$, solve $L_{pp}U_{pJ}=A_{pJ}$, then apply
$A_{>p,J}\gets A_{>p,J}-L_{>p,p}U_{pJ}$. Both operations depend only
on panel $p$ and the current contents of $J$. Updates to other groups
can wait as long as each group receives the panels in increasing order
before its first pivot.

The [single-worker trial](../../../crates/linearspan-dense/src/lu.rs)
uses groups of four 48-column panels on large inputs. A partial last
panel joins the final group. The
[update](../../../crates/linearspan-dense/src/lu/update.rs) needs scratch
only for the active group and uses the same inner reduction as an
immediate update. A later row exchange could change an earlier panel
before its deferred update. Ordinary partial pivoting therefore keeps
the immediate schedule. A failed trial returns to that schedule with
the original input.

## When a Cholesky pivot changes sign

Let $G=33I-11\mathbf{1}\mathbf{1}^\top$ in three dimensions. With
$A=G+h e_3e_3^\top$, the first two leading minors are $22$ and $363$.
The determinant is $363h$. Hence the last squared pivot is $h$.
Adding one ULP to 22 gives $h=2^{-48}$ and $L_{33}=2^{-24}$. At or
below zero the factorization must fail. A fixed absolute tolerance cannot
resolve these three cases across all units.

The detector also looks for error amplification from earlier columns.
For example, take $A=2B^\top B$ with rows of $B$ equal to $e_i-2e_{i+1}$.
The null vector has entries $2^{n-i}$ using one-based indices. Many
rounding errors can grow before the last column. A final subtraction in
binary64 can then give a substantial positive pivot for a singular matrix.

For the proposed triangular factor, perform a triangular solve with a
right-hand side of magnitude $\sqrt{A_{ii}}$ whose sign opposes the
partial dot product. Also propagate

$$
g_i=\frac{\sqrt{A_{ii}}+\sum_{j<i}|L_{ij}|g_j}{L_{ii}}
$$

on short dependency chains. A large $g_i$ can be pessimistic. An inverse
row solve can tighten it. The [probe](../../../crates/linearspan-core/src/minor.rs)
uses $2^{17}$ to request closer inspection. It is a heuristic and provides
no general proof that every accepted floating-point matrix is SPD.

For a disputed pivot use the original entries of its connected leading
component. If $J$ contains the earlier indices and $k$ is the pivot, then

$$
L_{kk}^2=\frac{\det A_{J+k,J+k}}{\det A_{J,J}},\qquad
L_{ik}=\frac{\det A_{J+i,J+k}}{\det A_{J,J}\, L_{kk}}.
$$

Here $J+i$ appends $i$ to the ordered index list. The second formula
matters because a rounded numerator divided by a newly corrected tiny
pivot can corrupt the rest of the column. Up to order three, short
product expansions suffice. For larger components through order 64,
binary scaling and integer elimination modulo distinct primes give the
determinants. Once the modulus exceeds twice a Hadamard bound, signed
reconstruction is unambiguous. The ratio and square root are rounded.

For larger components, minimizing $x^\top A x$ subject to $x_k=1$ on
a smaller support gives an upper bound on the Schur complement. A
nonpositive upper bound proves failure. A positive restricted solution
only suffices if every excluded coordinate has exactly zero gradient.
The implementation tries supports through order four in this case and
returns `NumericalInstability` when a required check remains unresolved.
The [dense](../../../crates/linearspan-dense/src/cholesky/pivot_tests.rs) and
[sparse](../../../crates/linearspan-sparse/tests/positive_definite.rs) tests
exercise these distinctions.

### A sufficient test before saving a second triangle

For an in-place factorization the original entries may be needed to
check a disputed pivot. A validated column-major lower triangle permits
a cheaper test. Sum $r_i=\sum_{j\ne i}|a_{ij}|$ from both halves of
the symmetric matrix by adding each stored off-diagonal to two rows.
For the bounded scales and $n\le 2^{20}$ used by the
[panel kernel](../../../crates/linearspan-dense/src/cholesky/panel.rs), the
positive summation has relative error below $2^{-32}$. Requiring every
computed radius to be smaller than $(255/256)a_{ii}$ leaves a strict gap
even after rounding. All Gershgorin intervals then lie in the positive
half-line. The factorization can omit the backup triangle and still checks
the computed pivots. Failure of this sufficient test leaves the ordinary
pivot checks and backup intact.

### When the next panel can start

After a block solve, write the panel below the diagonal as $B$. The
trailing update is $C_{ij}\gets C_{ij}-B_i B_j^\top$ for $i\ge j$.
Each entry needs just two rows of the finished panel and its own old
value. Once the first block of columns is updated, its diagonal block
and the rows below it are ready for the next factorization. The workers
updating later columns still read the previous panel.

The [parallel update](../../../crates/linearspan-dense/src/cholesky/panel.rs)
keeps one immutable copy of $B$ and assigns disjoint columns to workers.
Each dot product starts at positive zero, uses fused operations in the
same order as the serial update and rounds before the subtraction.
All workers finish before the packed storage is reused. The
[allocation test](../../../crates/linearspan-dense/tests/zero_alloc_dense.rs)
compares every output bit, including signed zeros, on a matrix whose
last strip is incomplete.

## PCG must check the result the caller receives

For a positive power of two $s$, solving $Ay=b/s$ yields $x=sy$. In exact
arithmetic the two relative residuals coincide. Put $u=2^{-1074}$,
$A=[2]$ and $b=[3u]$. The mathematical solution $1.5u$ rounds to $2u$
in binary64. Even if the scaled residual is zero, the returned residual
ratio is $|3u-4u|/(3u)=1/3$.

[Jacobi-PCG](../../../crates/linearspan-sparse/src/pcg.rs) measures the RHS norm
after scaling. If unscaling changes the iterate, it evaluates the residual
again using the stored solution $\widehat x$ in scaled coordinates,

$$
\frac{\|b/s - A(\widehat x/s)\|_2}{\|b/s\|_2}.
$$

A miss returns `Error::NumericalInstability`. The comparison rescales a
subnormal tolerance product before multiplying. This avoids accepting a
residual merely because a threshold rounded up. The true residual here is
a freshly computed matrix-vector product in working precision.

The solver first checks that both triangles agree. The sorted entries
of each CSC column then enumerate the corresponding row in increasing
index order. A gather produces the same ordered FMA chain as a scatter
through successive columns. Once $r^+=r-\alpha A p$ is known, the buffer
holding $Ap$ can store $z=M^{-1}r^+$. One pass computes both
$(r^+)^\top r^+$ and $(r^+)^\top z$ in the same four-lane order as BLAS
dot. The former only screens for convergence. Near the threshold or at
extreme scales the solver uses its compensated norm. A zero inner product
after an exact step is acceptable if the recomputed residual passes.

## Discrete Lyapunov doubling and symmetry

For $X=AXA^\top+Q$, start with $F_0=A$, $X_0=Q$. At step $j$,

$$
F_j=A^{2^j},\qquad
X_j=\sum_{i=0}^{2^j-1} A^i Q (A^\top)^i .
$$

Thus $F_j X_j F_j^\top$ supplies exactly the next $2^j$ terms. Square $F_j$
and add that update to $X_j$. For $\rho(A)<1$ the power tends to zero.
A small update alone can also occur for $Q=0$ and an unstable $A$.
[The solver](../../../crates/linearspan-dense/src/matrix_eq.rs) checks the power
and the update before writing output.

For nonzero $Q$, the symmetry test divides each absolute off-diagonal
difference by $\|Q\|_F$. An absolute floor of 1 on the denominator would
misclassify $10^{-200} e_1 e_2^\top$ as symmetric. With $A=0$, the correct
answer is $X=Q$. Averaging the two off-diagonal entries would create a
relative Frobenius error of $1/\sqrt{2}$.

### Exact cancellations in diagonal Sylvester equations

When both factors are diagonal, $X-AXB=C$ gives
$X_{ij}=C_{ij}/(1-A_{ii}B_{jj})$. For $a=1+2^{-40}$ and $b=1-2^{-40}$,
the denominator is $2^{-80}$, yet $ab$ rounds to 1. The fused expression
`(-a).mul_add(b, 1.0)` retains the gap. The same evaluation forms diagonal
entries of the Kronecker fallback. Diagonal Lyapunov solves additionally
require every $|A_{ii}|<1$, even for a zero right-hand side.

### A small inverse entry can carry an entire equation

For $B=A^{-1}$, $D=C^{-1}$, $H=BU$ and $K=D+VH$, the Woodbury result is
$X=B-HY$ with $KY=VB$. Consider $B=I$, $D=1$, $U=2^{54}e_1$ and
$V=e_1^\top$. Losing the leading entry $1/(1+2^{54})$ barely changes the
norm of the inverse but makes the first diagonal entry of the product
with the original matrix zero. Test both left and right residuals.

Rank one uses the bordered numerator

$$
KX_{ij}=DB_{ij}+\sum_{r,s} V_r U_s
        (B_{ij}B_{rs}-B_{is}B_{rj})
$$

for severe cancellation. A four-factor integer sum preserves the
numerator before division. For higher ranks the
[update](../../../crates/linearspan-dense/src/matrix_eq/woodbury.rs) can recover
small rows and columns from $VX=DY$ and $XU=PD$ where $PK=H$.
These tests address disappearing rows or columns. Individual entries
can still lose relative accuracy. Ill-conditioned products can have large
absolute residuals even when a rounded inverse is componentwise accurate.

## Spectra and residuals

### Averaging before a generalized eigensolve

Let $\mu=2^{-1074}$, $B=\mu I$, $A_{01}=\mu$ and every other entry of
$A$ be zero. The symmetric part of $A$ has off-diagonals $\mu/2$.
Rounding them to binary64 gives a zero matrix. In the correct working
units $D=2^{537}I$, the matrix $DBD$ is the identity and the off-diagonals
of $D\operatorname{sym}(A)D$ are $1/2$. Its eigenvalues are $\pm1/2$.

[`GenSymEig`](../../../crates/linearspan-dense/src/symeig.rs) keeps the
factor $2^{-1}$ separate from the sum whenever averaging can lose a
subnormal bit. Combining it with both diagonal exponents applies a
single shift. The same rule for $B$ keeps the positive-definiteness
test from inspecting a prematurely rounded matrix. For example, a
two-by-two matrix with diagonal $2\mu$ and off-diagonals $3\mu$ and
zero has a positive definite symmetric part. Rounding $1.5\mu$ to
$2\mu$ makes it singular.

If both symmetric parts are diagonal, divide $A_{ii}$ by $B_{ii}$
directly. For $A_{ii}=\mu$ and $B_{ii}=2$, two divisions by $\sqrt{2}$
could each round to $\mu$. A single division rounds to zero, which
the solver rejects because the root is nonzero. Test $AV=BV\Lambda$
in common scaled units and check $V^\top B V=I$ after restoring the
eigenvectors.

### Certifying two symmetric eigenvalues

With diagonal entries 1 and off-diagonals 2 and $2^{-60}$, the smaller
eigenvalue of the symmetric part is $-2^{-61}$. Averaging first in
binary64 makes it zero. Another failure occurs for
$A=\left(\begin{smallmatrix}\mathrm{MAX}&\mu\\\mu&\mu\end{smallmatrix}\right)$
and $B=2I$. The off-diagonal puts the smaller root just below $\mu/2$.
It is nonzero but rounds to zero. Returning a structural zero would give
the wrong rank.

The [two-by-two solver](../../../crates/linearspan-dense/src/symeig/pencil.rs)
retains both triangles. Write $a,d$ and $b,e$ for the diagonals of
$A$ and $B$. Let $z$ and $u$ be the sums of their respective off-diagonals.
All formulas below use symmetric parts. Define

$$
P_A=4ad-z^2,\quad P_B=4be-u^2,\quad C=2ae+2bd-zu.
$$

For $b>0$, the sign of $P_B$ settles positive definiteness. The
characteristic equation is $P_B\lambda^2-2C\lambda+P_A=0$. Its coefficients
give the inertia at zero. To check a rounding boundary $t$, count the
negative and zero eigenvalues of $A-tB$. Congruence by $B^{-1/2}$
preserves these counts, so they count roots below and at $t$.
The determinant and trace suffice. At a midpoint of adjacent floats
$x,y$, expand $2A-(x+y)B$ as products of original entries, keeping
$x,y$ separate. Accumulating products of up to four factors preserves
the determinant sign. The ordinary case takes $B=I$. Both solvers use
the same [nearest-even search](../../../crates/linearspan-dense/src/symeig/sturm.rs).

For directions, $Av$ and $Bv$ must be parallel. Write
$Q=bz-au$, $R=ez-du$, $T=ae-bd$. A direction $(x,y)$ satisfies

$$
Qx^2-2Txy-Ry^2=0,\qquad C^2-P_AP_B=4(T^2+QR).
$$

Add the square root of $T^2+QR$ to $T$ with the sign of $T$, obtaining
$H$. The directions $(H,Q)$ and $(-R,H)$ avoid subtracting nearly
equal roots. For a repeated root, reduce a pair of coordinate vectors
in the $B$ inner product and take a short vector and its $B$-orthogonal
complement. Distinct exact roots also admit the identity
$\operatorname{adj}(A-\lambda_i B)=(\lambda_j-\lambda_i)\det(B)v_i v_i^\top$,
where $v_i^\top Bv_i=1$.

A finite pair of roots can still have eigenvectors that round to the
same line. Check the stored columns against $V^\top BV=I$. The
exceptional path rejects entrywise defects above $4\sqrt{\epsilon}$,
where $\epsilon=2^{-52}$. This threshold allows for loss of precision
in a nearly singular metric. A replacement using a common multiplier
must also pass the original equation. For subnormal eigenvalues allow
up to $(\mu/2)|(Bv)_i|$ per residual component for final rounding.
These checks apply to difficult pairs. Ordinary inputs retain the
usual rounded factorization.

### Splitting a symmetric tridiagonal problem

At a nonzero coupling $\beta$ between rows $j$ and $j+1$, choose
$\theta>0$ and set $w=\operatorname{sign}(\beta)\sqrt\theta\,e_j+
e_{j+1}/\sqrt\theta$. Subtracting $|\beta|ww^\top$ removes both
off-diagonal entries and shifts the adjacent diagonals by
$-|\beta|\theta$ and $-|\beta|/\theta$. For nonzero neighboring
diagonals the choice $\theta=\sqrt{|d_j|/|d_{j+1}|}$ makes the two
relative shift magnitudes equal. The [solver](../../../crates/linearspan-dense/src/symeig/dc.rs)
bounds this ratio and uses $\theta=1$ if either diagonal is zero.

The resulting blocks have independent eigenproblems. They can share
the parent's scratch by taking disjoint slices until the rank-one merge.
Both slices must fit, including aligned packing space. Otherwise the
children run in order. Each child keeps its serial reduction order
when the two run concurrently. The parent combines the left and right
spectra in a fixed order regardless of which child finishes first.

### A small subdiagonal can still determine the roots

The matrix with zero diagonal and off-diagonal entries $2^p$ and
$-4\cdot 2^{-p}$ has characteristic polynomial $\lambda^2+4$.
Deleting the small subdiagonal can give tiny normwise reconstruction
error and still replace both eigenvalues by zero. The
[real Schur solver](../../../crates/linearspan-dense/src/schur.rs) checks
the product of the coupling terms before deflating a block. It uses the
sign of $((a-d)/2)^2+bc$ to distinguish a real pair from a complex pair.

Diagonal similarity preserves the spectrum while changing the geometry.
After $D^{-1}P^\top A P D=Q S Q^\top$, factor $DQ=UR$ and form
$Z=PU$. In exact arithmetic $T=Z^\top A Z=RSR^{-1}$. This restores an
orthogonal basis in the original coordinates. A conjugate pair can have
representable eigenvalues even when a required subnormal off-diagonal in
the standard real block cannot represent its radius accurately enough.
In that situation `real_eigenvalues` may succeed while `RealSchur::factor`
returns `NumericalInstability`.

Eigenvectors in a repeated eigenspace can rotate. Singular vectors can
change signs in pairs. The [NumPy/SciPy checks](../../../tools/oracles/scipy_oracles.py)
compare spectra, relative reconstruction error, and the absolute Frobenius
norm of each orthogonality defect on repeated and clustered cases. For
instance, dividing $\|Q^\top Q-I\|_F$ by $\|I\|_F=\sqrt n$ would relax a
fixed absolute threshold as dimension grows.

### Reusing the output bases for a short SVD

For $m\ge n$ write the bidiagonal reduction as $B=Q_L^\top A Q_R$.
Each basis is a product of Householder reflectors. A reflector
$H_j=I-\tau_j v_jv_j^\top$ has $v_j=(0,\ldots,0,1,t_j)^\top$,
with the leading one at index $j$. Later reflectors fix $e_j$.
When expanding the product in reverse order, first apply $H_j$ to
the columns on its right. Its tail $t_j$ is then dead and the same
column can hold

$$
H_j e_j=(0,\ldots,0,1-\tau_j,-\tau_j t_j)^\top.
$$

The [short reduction](../../../crates/linearspan-dense/src/svd/bidiag.rs)
stores the two sets of tails directly in the two thin output bases. The
right reflectors start one index later, so the first right basis vector
stays $e_1$ through this step. The bidiagonal QR sweeps rotate both
bases afterwards. For wide matrices, transpose the input and exchange
the roles of the bases.

### Certifying a short outer product

For a nonzero pivot $p=A_{ij}$, write $c=A_{:j}$ and $r=A_{i:}$.
The identities $p A_{kl}=c_k r_l$ for every $k,l$ are equivalent to
$A=c r/p$. An ordinary floating-point product test can miss a second
direction. For example, $(1+2^{-52})(1-2^{-53})$ rounds to one but is
strictly larger. When each nonzero magnitude is in $[2^{-200},2^{200})$,
both products and their fused rounding residuals fit comfortably in
binary64. Compare both parts of each product before declaring rank one.
If the proof fails, continue with the full bidiagonal reduction.

The only positive singular value is
$\sigma=\|A\|_F=\|c\|_2\|r\|_2/|p|$. Computing the norms of the two
vectors avoids another pass over the entire matrix. The implementation
keeps the square and sum residuals, corrects both reciprocal norms with
one Newton step and corrects the final reciprocal. For a relative
error $t$ in a reciprocal square root, the exact update leaves
$-3t^2/2-t^3/2$. With at most 64 entries per vector, the implementation
uses a conservative relative guard of $2^{20}u^2$, where $u=2^{-53}$.

If the corrected value could cross a midpoint between adjacent floats
$x,y$, compare $4\sum A_{ij}^2-x^2-2xy-y^2$ to zero with the exact
product accumulator. Never form the rounded sum $x+y$. An exact zero
selects the even significand. The permitted input exponents imply that
every nonzero difference is at least $2^{-506}$ in magnitude, so its
sign survives conversion back to binary64.

Normalize $c$ and $\operatorname{sign}(p)r^\top$ to obtain the leading
vectors. For either unit vector $w$, let $s$ be the sign of $w_0$,
choosing either sign at zero. Then

$$
H=I-\frac{(w+s e_0)(w+s e_0)^\top}{1+|w_0|}
\quad\text{satisfies}\quad He_0=-s w.
$$

The remaining columns of $H$ complete the thin basis. Near a coordinate
axis, evaluating $1-w_j^2/(1+|w_0|)$ can erase a tiny diagonal entry.
For $j>0$ with $|w_j|>3/4$, use the equivalent expression
$|w_0|+\sum_{i\ne 0,j} w_i^2/(1+|w_0|)$.

### Keeping clustered singular vectors at unit length

In a shifted bidiagonal QR sweep the scalar recurrence determines all
rotation coefficients. Applying a rotation to one basis can wait until
the next pair of coefficients is ready. Each basis still receives its
rotations in the original order. The last pending rotation must run
before leaving the sweep.

For a computed rotation, $c^2+s^2$ can differ slightly from one. Many
sweeps through a tight cluster can then change the length of a vector
while its inner products with other columns stay small. On the QR path,
if two adjacent positive singular values are within $\sqrt{\epsilon}$
of each other in relative terms, check both bases. Rescale columns whose
norm differs from one by more than $4\epsilon$. The scalar recurrence
computed the singular values independently, so leave them unchanged.

For a vector with at most 64 entries, sum the rounded squares in eight
lanes and merge them in pairs. The longest addition path has depth
$d=\lceil m/8\rceil+2$. If that result is within $(12-d)u$ of one, the
exact sum of those rounded squares differs from one by less than
$12.01u$. Including the final two roundings of the compensated sum and
its square root puts the norm within $8u=4\epsilon$ of one. All other
columns take the ordinary norm check.

### Keeping small factors in the singular-vector reconstruction

In the bidiagonal divide-and-conquer merge, let $D_i=d_i^2$ denote the
squared active poles and $S_r=\sigma_r^2$ the interlaced squared roots.
The update weight for index $i$ has a squared magnitude equal to
$S_{m-1}-D_i$ times a product of ratios $N/B$.

| Position | $B$ | $N$ | Complement $G$ |
| --- | --- | --- | --- |
| $r<i$ | $D_i-D_r$ | $D_i-S_r$ | $S_r-D_r$ |
| $i\le r<m-1$ | $D_{r+1}-D_i$ | $S_r-D_i$ | $D_{r+1}-S_r$ |

The interlacing gives $0\le G\le B$ and $N/B=1-G/B$. Compute the
differences by factoring the difference of squares and keeping the root's
offset from its origin. Computing $G$ as $B-N$ would lose the small gap
that this step needs to preserve.

For $0\le G<B/2$, set $x=G/B$. Given a running product $m+c$, compute
$t=\mathrm{fl}(mx)$, $y=\mathrm{fl}(m-t)$ and $e=(m-y)-t$. Since $y$
lies between $m/2$ and $m$, Sterbenz's lemma makes $m-y$ exact. The
two-part subtraction retains the low part $e$ of $m-t$. Carry
$c\leftarrow(c-cx)+e$ and $m\leftarrow y$, with a common binary scale
for both parts. Division and multiplication still round. When $G\ge B/2$,
use $N/B$ directly to retain ratios close to zero.

A [regression test](../../../crates/linearspan-dense/src/svd/secular.rs)
uses 256 factors $(1-2^{-56})^2$. Each rounds to one in isolation. For
an initial weight of magnitude two, the final correctly rounded magnitude
is $2(1-2^{-48})$. The [SciPy fixture](../../../crates/linearspan-bench/src/scipy.rs)
also checks a 1,024-dimensional cluster with spacing $10^{-11}$ and
requires identical singular values and vectors for sequential and
four-thread requests. Its orthogonality check uses the absolute Frobenius
norm on each basis.

### Residual and solution accuracy

For a nonsingular linear system, $\widehat x-x=A^{-1}(A\widehat x-b)$.
This gives the forward error bound
$\|\widehat x-x\|_2/\|x\|_2 \le \kappa_2(A)\|A\widehat x-b\|_2/\|b\|_2$
for $b\ne0$. A small residual can coexist with inaccurate coefficients
on ill-conditioned data. [NIST regression checks](../../../crates/linearspan-bench/src/nist.rs)
therefore score coefficients independently.

### How a nonzero scale can still lose a mode

Take $A=\mathrm{diag}(10^{-308},10^{308})$. A shift of $-38$ leaves the
first entry nonzero but discards many of its low bits. Undoing the shift
gives about $9.9995232\cdot10^{-309}$. A common downward shift $s$ must
therefore satisfy $s\ge\min(0,-1022-e_{\min})$, where $e_{\min}$ is
the smallest nonzero entry exponent. The bound keeps normal inputs
normal and forbids shifting an existing subnormal down. The same rule
applies to symmetric eigenvalues and spectral subproblems.

A second failure can occur in the solve. With $A=I$ and
$b=(\mathrm{MAX},2^{-1074})^\top$, the exact solution is $b$, yet a
single centered shift can erase its second component. The
[wide-range path](../../../crates/linearspan-dense/src/svd/range.rs) computes

$$
u_j^\top b=m_j 2^{h_j},\quad \sigma_j=d_j2^{g_j},\quad
x_i=\sum_j v_{ij}(m_j/d_j)2^{h_j-g_j}.
$$

Each projection is accumulated exactly before rounding its normalized
mantissa. Division takes place at ordinary scale. Each output sum uses
an integer accumulator and rounds once, including when subnormal. A
nonzero rounded projection can have exponent from $-2148$ through $2112$
for at most $2^{64}$ binary64 products. Subtracting the singular-value
exponent extends this to $[-3171,3186]$. The
[shifted triple sum](../../../crates/linearspan-core/src/exact.rs) allows
$\pm3200$ and uses 200 64-bit words per sign. The divisions and computed
singular vectors still carry floating-point error.

The common window must protect both projections. For example, take
$A=(2^{-200},2^{-800},0)^\top$ and $b=(0,2^{-600},2^{600})^\top$.
The leading left vector has second component about $2^{-600}$.
Its dot product with $b$ rounds to zero at the original scale, although
division by the singular value gives a representable $2^{-1000}$.
Keeping the RHS alone in range would not suffice.

On the shared path, nonzero entries of the retained bases and both
scaled vectors have exponents at least $-459$. Each is a multiple of
$2^{-511}$, so any product and any cancellation live on a grid no
finer than $2^{-1022}$. Scaled vector exponents are at most $459$,
leaving headroom for every term in an addressable vector. Otherwise the
solve uses separate exponents.

A representable product can still disappear before cancellation. For
$A=(1,1,1,0,1)^\top$ and $b=(2^{60},1,-2^{60},0,t)^\top$, the answer is
$(1+t)/4$. Adding the first two terms before cancellation can leave only
$t/4$. Test both $t=0$ and $t=1$. For a row $a$ of $U^\top$ or $V$,
$\sum_j |a_j x_j| \le \|a\|_2 \sqrt n \max_j|x_j|$ with row norm at most
one up to roundoff. The solve retries just the rows whose computed
magnitude is within $8\varepsilon n\sqrt n \max_j|x_j|$ of zero, using
an exact sum of the products. Errors in the computed singular vectors
remain outside this screening test.

One subtlety is $b\in\mathrm{Null}(A^\top)$. The computed left basis can
leave projection noise. Returning zero on the separate-exponent path
requires the entire result to lie below half a subnormal ULP and each
nonzero projection to be small relative to **every active product**.
Two large terms can cancel exactly, leaving a genuine small term. For
$A=(2,2,2,2)^\top$ and $b=(1,-1,2^{-1074},0)^\top$, the true solution
$2^{-1077}$ is outside the output range. Comparing only with the sum of
absolute products could mistake this underflow for projection noise.
The [regression tests](../../../crates/linearspan-dense/tests/spectral_regressions.rs)
cover both outcomes. The rational oracle checks each component, since
a normwise error would miss total loss of the smaller one.

### Rounding the final bidiagonal pair

For the terminal block $B=\left[\begin{smallmatrix}f&g\\0&h\end{smallmatrix}\right]$
the polynomial

$$
P(t)=(\sigma_1^2-t^2)(\sigma_2^2-t^2)
= f^2 h^2 - t^2(f^2+g^2+h^2)+t^4
$$

distinguishes adjacent rounded answers near the ends of the binary64
range. The small root is at most $\min(|f|,|h|)$. The larger lies
between the largest entry magnitude and twice that magnitude. On each
interval, [compare exact signs](../../../crates/linearspan-dense/src/svd/range.rs)
at rounding midpoints. Combine the global and local scales first to avoid
rounding a subnormal twice.

Before iteration, split the bidiagonal at exact zeros of its superdiagonal.
An unreduced block of order $k$ has a nonzero minor of order $k-1$ from
its first $k-1$ rows and last $k-1$ columns. Its rank drops by one
exactly when the product of its diagonal entries vanishes.

When a divide-and-conquer merge loses rank, retry QR on the saved
bidiagonal unless the original matrix has a provable rank bound. Zero
rows and equal or opposite rows contribute no new directions. The
same reasoning applies to columns. Compare this bound with the number
of modes above the default relative tolerance. Counting every positive
output here could let roundoff in a repeated column hide a genuine
small singular value in another block. The comparison only selects
the algorithm and never truncates the reported spectrum. If a direction
is still missing after QR, check the original matrix.

For a square lower bidiagonal matrix with a nonzero subdiagonal entry,
factor the transpose and exchange the two bases. The transpose is
already upper bidiagonal. This avoids a reflector that could mix an
extremely small diagonal entry with its much larger neighbor. Diagonal
and ungrouped general lower triangles keep their original orientation.

### Recovering small singular values of a triangular block

A normwise residual can miss an entire direction. For instance, dropping
the smallest singular value of
$\left[\begin{smallmatrix}1&0&0\\1&t&0\\1&1&1\end{smallmatrix}\right]$
costs only about $|t|/2$ in the residual. The corresponding diagonal
entry of the inverse should be $1/t$.

[Triangular recovery](../../../crates/linearspan-dense/src/svd/triangular.rs)
works on independent blocks with exact zero couplings. A common row and
column permutation can expose interleaved blocks. Use it only when every
component has order at most three or is bidiagonal, and keep the
bidiagonals upper during reduction. Restore the row order of both bases
afterwards. A block of order $k$ must have exactly $k$ columns supported
there across the two bases. Otherwise equal roots may have mixed between
blocks and the correspondence is ambiguous.

Let $t=A_{jj}$ be a nonzero diagonal of smallest magnitude in a
nonsingular block. With $g$ the penultimate singular value,

$$
1=t\sum_i V_{ji}U_{ji}/\sigma_i,\qquad
\left|t\sum_{i<k} V_{ji}U_{ji}/\sigma_i\right|\le |t|/g.
$$

Cauchy–Schwarz gives the bound. For $|t|\le\epsilon g$ and
$|V_{jk}U_{jk}|\ge 1/16$, the last term gives both the sign and a
magnitude estimate. Otherwise divide the product of the diagonal by
the resolved singular values, tracking powers of two separately. Each
basis determinant follows from a QR factorization if the sign is in doubt.
A poorly resolved neighbor can transfer its error into this quotient.
Retain the original value when the two estimates agree within the
estimated relative uncertainty $16k\epsilon\sigma_1/g$. These screens
select a correction and do not define numerical rank.

In order three, two small roots can lose accuracy together. Form the
adjugate $J$ from separately scaled minors with exact accumulation
before rounding. In the complements of the leading singular vectors,

$$
V_{2:3}^\top J U_{2:3}
=\det(U)\det(V)\operatorname{diag}(\sigma_1\sigma_3,\sigma_1\sigma_2).
$$

The computed bases can span these planes in different coordinates.
A two-by-two SVD of the projected matrix recovers the larger product
and the directions associated with $\sigma_3$. Divide this product by
$\sigma_1$ for $\sigma_2$ and divide $|\det A|$ by it for $\sigma_3$.
If all minors vanish exactly, the block has rank at most one.

### Deciding a subnormal rounding from the input

Let $\mu=2^{-1074}$ and test a midpoint $\delta=(2h+1)\mu/2$.
Every entry of $M=2A/\mu$ is an even integer. Every leading principal
minor of $M^\top M-(2h+1)^2 I$ is odd, so no root can equal the midpoint.
The [integer sign check](../../../crates/linearspan-core/src/minor.rs)
uses prime fields and a Hadamard bound. A negative determinant suffices
when only one root can lie below the test point. For multiple candidates,
count sign changes in the sequence of leading minors starting with one.
These are the negative pivots of the unpivoted $LDL^\top$ factorization.

The [interval test](../../../crates/linearspan-dense/src/svd/midpoint.rs)
usually avoids modular elimination. Write $T=tA^{-1}$ and
$K=T^\top T$. If $B$ omits row and column $j$, then $T$ differs from
the embedded $tB^{-1}$ by a rank-one matrix. Bounding both the 1-norm
and infinity norm of $tB^{-1}$ by $1/2$ places every eigenvalue of $K$
except its largest below or at $1/4$. For $L=(t/\delta)^2>1$ and
$d_i=e_j^\top K^i e_j$, use the two implications

$$
\begin{aligned}
d_i-Ld_{i-1}\ge0 &\implies \lambda_{\max}(K)\ge L,\\
2d_i-(2L+1)d_{i-1}+L d_{i-2}<0 &\implies \lambda_{\max}(K)< L.
\end{aligned}
$$

The first expression is a weighted sum of $x-L$ over the spectrum.
The second is a weighted sum of $(2x-1)(x-L)$ with nonnegative weights,
so a negative value requires an eigenvalue in $(1/2,L)$. Only the
largest can be there. Outward rounding encloses each moment. If the
intervals do not decide the comparison, use the exact signs.

These checks are exceptional. Each moment takes two triangular solves.
One exact sign uses quadratic storage and a cubic elimination per prime.
A count can require a sign for each column prefix. Orders below 128 use
bounded stack arrays for these comparisons. Larger orders reuse the
merge workspace. An exact null direction returns zero. A nonzero root
rounding to zero raises `NumericalInstability`. See the
[public regressions](../../../crates/linearspan-dense/tests/spectral_regressions.rs)
for midpoint, orientation and inverse checks.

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

The reverse can happen when scaling down. The eigenvalues of
$\left[\begin{smallmatrix}M&1\\1&0\end{smallmatrix}\right]$, with
$M=\mathrm{MAX}$, have product $-1$. The small root rounds to
$-1/M$, a representable subnormal. A downward shift that preserves
every input can erase this root before the units are restored.
For isolated pairs the [QR solver](../../../crates/linearspan-dense/src/symeig/qr_iter.rs)
restores the input units before solving, scales the rotation angle's
numerator and denominator together, and recovers the small root from
the determinant when subtraction loses precision.

At a rounding boundary use $P(x)=(a-x)(d-x)-b^2$. For a symmetric
pair with entries $a,b,d$, the sign of $4P(x+h/2)$ comes from an exact
sum of products of binary64 numbers. This works even when the midpoint
itself lies beyond the representable range. At
$\pm(M+2^{970})$, the midpoint lies outside the two diagonal entries.
A nonpositive value means the corresponding root rounds to infinity.
At $\pm u/2$, compare with the sign at zero to detect a small root
that would disappear. The [regressions](../../../crates/linearspan-dense/tests/spectral_regressions.rs)
include adjacent inputs on opposite sides of both boundaries.

If a nonzero could have become zero during the solve or on restoring units, the
[rank check](../../../crates/linearspan-dense/src/spectral_rank.rs) asks whether
the original binary64 matrix has rank above the surviving count $r$. Work
with the integer matrix obtained by dividing by $u$, or the sum with its
transpose for symmetric problems. A nonzero minor of order $r+1$ modulo
any odd prime proves a direction was lost. A zero residue alone is
inconclusive. If all such minors vanish modulo distinct primes whose
product exceeds their Hadamard bound, they vanish over the integers.
This rare path can require several elimination passes. It cannot diagnose
a mode that disappeared earlier during reduction.

### Counting tridiagonal roots at rounding boundaries

A residual bound relative to $\|T\|$ can hide the loss of a small root.
For example, take the tridiagonal with diagonal $(u,u,0)$ and off-diagonal
$(b,c)$, where $u=2^{-1074}$. At $u=0$ the null vector is $(c,0,-b)$.
Its first-order eigenvalue correction is $uc^2/(b^2+c^2)$. Interchanging
$b=1$ and $c=2$ moves the root across $u/2$. For $b=c=1$ the first-order
term lands exactly on the midpoint. Evaluating the determinant there
gives $-u^3/8$, so the root is slightly larger and rounds to $u$.

For an original symmetric tridiagonal with diagonal $d$ and links $e$,
the leading minors of $T-xI$ satisfy

$$
p_0=1,\qquad p_1=d_1-x,\qquad
p_j=(d_j-x)p_{j-1}-e_{j-1}^2p_{j-2}.
$$

Start a new sequence at every exact zero link. Within a connected block
the number of sign changes, omitting zeros, counts roots below $x$.
A zero final minor adds one root exactly at $x$. Compare the counts at
$-u/2$, zero and $u/2$ to distinguish an exact nullspace from underflow.
The analogous outer boundaries are $\pm(\mathrm{MAX}+2^{970})$.
For an unresolved root, bisect the ordered binary64 magnitudes and
compare at adjacent rounding midpoints. Equality selects the even endpoint.

The [implementation](../../../crates/linearspan-dense/src/symeig/sturm.rs)
represents the matrix and midpoints in units of $2^{-1075}$.
A row of the resulting integer matrix has norm below $2^{2101}$, so the
order-$j$ Hadamard bound is $2^{2101j}$. Only three consecutive minors
are live. Their signed radix-$2^{30}$ digits fit on a bounded stack
below order 128 and in the reusable workspace at larger orders.

Two limits matter. The QR or divide-and-conquer basis retains the usual
backward-error guarantee. Refining a root alone cannot guarantee relative
accuracy of its eigenvector within a tight cluster. Also, the recurrence
requires original coefficients. Rounded Householder data from a dense
matrix would certify a different input.

## Symbolic fill belongs to an ordering

Eliminating vertex $v$ joins every pair of remaining neighbors. Its column
contributes one diagonal plus the number of these neighbors to the symbolic
Cholesky factor. In a six-vertex star, eliminating the center first produces
$6+5+4+3+2+1=21$ entries. Eliminating the leaves first produces
$5\cdot2+1=11$. The [independent graph test](../../../crates/linearspan-sparse/tests/amd_symbolic.rs)
checks the count for the actual permutation against explicit elimination.
A different solver's ordering requires its own bound.

For example, build a bipartite graph with $4k$ left and $7k$ right
vertices and store the upper triangle with all diagonals. The seven
right blocks select left blocks using the
bit masks `[3,15,15,12,7,3,12]`. Each set bit adds all $k^2$ edges between
the two blocks. For $k=12$, the AMD 0.2.2 permutation in the
[reference workload](../../../crates/linearspan-bench/src/ordering.rs) requires 4,062
strict entries. On the same input another order used 3,918 strict entries,
or 4,050 with the diagonal. Even including that diagonal would underestimate
the reference requirement. Applying the inverse permutation instead gives
4,241 strict entries.

Use `strict_lnz_for_order` on the assembled matrix and actual ordering.
For $n$ vertices and $F$ strict entries the three CSC arrays occupy
$(n+1+F)\operatorname{sizeof}(\text{usize})+F\operatorname{sizeof}(f64)$
bytes of logical payload. On a 64-bit target this example needs 66,056 bytes.
[`SparseCholesky`](../../../crates/linearspan-sparse/src/cholesky.rs) stores
one value per symbolic entry, including the diagonal. In an exact supernode,
the row list for each successive column is the preceding list without its
first row. One start offset per column lets these lists share storage.
The solver also stores permutations, matrix copies and work arrays.
Payload size alone cannot certify peak memory.
