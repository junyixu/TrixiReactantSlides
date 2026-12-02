#import "@preview/touying:0.6.1": *
#import themes.metropolis: *

#show: metropolis-theme.with(
  aspect-ratio: "16-9",
  footer: self => self.info.title,
  config-info(
    title: [Unstructured meshes on TPUs],
    subtitle: [Array code on unstructured, locally refined and nonconforming P4est meshes],
    author: [Junyi Xu],
    date: datetime(year: 2026, month: 11, day: 30),
    institution: [Summer research],
  ),
)

#set text(font: "Adwaita Sans", size: 19pt)
#show raw: set text(font: "Fira Code", size: 0.9em, features: (calt: 0))  // no `===` ligature
#set table(inset: (x: 6pt, y: 4pt), stroke: 0.5pt + luma(180))
#show table: set text(size: 15pt)

#let ok = text(fill: rgb("#2e7d32"), weight: "bold")[✓]
#let no = text(fill: rgb("#c62828"), weight: "bold")[✗]
#let warn = text(fill: rgb("#ef6c00"), weight: "bold")[!]
#let small(body) = block(above: 0.8em, text(size: 12.5pt, fill: luma(70), body))
#let hi(body) = text(fill: rgb("#1565c0"), weight: "bold", body)

// schematic tree: an m × m block of elements (side s); `fine`: which half is refined once more
#let cells(m, s) = grid(
  columns: m,
  ..range(m * m).map(_ => rect(width: s / m, height: s / m, stroke: 0.35pt + luma(90))),
)
#let cells-half(m, s) = grid(
  columns: calc.quo(m, 2),
  ..range(calc.quo(m * m, 2)).map(_ => rect(width: s / m, height: s / m, stroke: 0.35pt + luma(90))),
)
#let tree(m, s, fine: none) = box(stroke: 1.4pt + black, {
  if fine == "left" {
    grid(columns: 2, cells-half(2 * m, s), cells-half(m, s))
  } else {
    cells(m, s)
  }
})

#title-slide()

= Outline <touying:hidden>

#outline(title: none, indent: 1em, depth: 1)

= Setup

== How far is the array code from unstructured meshes?

#grid(
  columns: (1.75fr, 1fr),
  gutter: 1em,
  [
    #set text(size: 15pt)
    Goal: find out whether unstructured meshes set a hard limit for the array code, or only need
    a different data layout. Test: meshes that differ *only* in connectivity and refinement.

    - *Fixed*: Trixi's "flag" domain (curved), linear advection, Dirichlet boundaries,
      polynomial degree 3, weak form, Float32.
    - *Unstructured*: Abaqus mesh, 24 trees. *Structured*: a 4 × 6 brick of trees, same mapping.
      Both are `P4estMesh` (next slide).
    - *E29 (uniform)*: every tree refined $L$ times.
    - *E30 (new)*: refined $L$ times, then *half of the domain once more*: 12 of the 24 trees as a
      whole (#hi[per-tree levels], mortars only between trees), or the left half of every tree
      (#hi[local refinement], mortars inside every tree). All four E30 meshes have
      $24 (4^L + 4^(L+1)) \/ 2$ elements.
  ],
  [
    #set align(center)
    #let pair(a, b) = grid(columns: 2, gutter: 3pt, a, b)
    #pair(tree(4, 3em), tree(4, 3em))
    #text(size: 12pt)[uniform (E29)]
    #v(0.3em)
    #pair(tree(8, 3em), tree(4, 3em))
    #text(size: 12pt)[per-tree levels (E30)]
    #v(0.3em)
    #pair(tree(4, 3em, fine: "left"), tree(4, 3em, fine: "left"))
    #text(size: 12pt)[local refinement (E30)]
    #v(0.2em)
    #text(size: 11pt, fill: luma(70))[Thick: trees; thin: elements. 2 of the 24 trees.]
  ],
)

== Test cases: two Trixi flag elixirs

#[
  #set text(size: 17pt)
  - *Unstructured*: `p4est_2d_dgsem/elixir_advection_unstructured_flag.jl`. I use its Abaqus mesh
    (24 trees) as it is.
  - *Structured*: `structured_2d_dgsem/elixir_advection_waving_flag.jl`. Same `f1`–`f4` and
    transfinite mapping, same physics.

  #block(stroke: 1.5pt + orange, inset: 0.8em, radius: 4pt)[
    #hi[Difference]: for the structured mesh I do *not* run `StructuredMesh`. I put the same mapping
    on a `P4estMesh((4, 6))` brick of trees, with the same number of elements as the unstructured
    mesh.
  ]

  Why:
  - The project's scope is `P4estMesh`: the array prototype and Trixi's GPU (KernelAbstractions)
    path are both built on it.
  - Then the two meshes differ *only* in connectivity (tree neighbours and orientations); data
    structures, kernels and element count are the same. Any time difference comes from the
    connectivity.
  - Cost: the waving-flag elixir itself (with `StructuredMesh`) is not run.
]

== Ways to find the neighbours of a face

#table(
  columns: (1.25fr, 3fr, auto, auto),
  [*Path*], [*Neighbour values*], [*Unstructured*], [*Local refinement*],
  [gather], [one gather per element face (index = data)], [#ok], [#ok],
  [`faces`], [slices of one brick-shaped block, no gather], [#no], [#no],
  [tree blocks (E29)], [slices inside each tree; one gather of *whole tree faces* between trees], [#ok],
  [#no],
  [multi-level tree blocks (*new*)], [as above, trees grouped by level; mortars on tree faces], [#ok],
  [per tree only],
  [fused Pallas (E29)], [one TPU kernel per RK stage on tree blocks; tree faces gathered by XLA], [#ok],
  [#no],
)

#[
  #set text(size: 15pt)
  - On a TPU a gather costs about 8 ns *per index*, almost independent of how much each index reads
    (E6). One index per element face is slow; one index per tree face (hundreds of nodes) costs
    about as much as a copy.
  - All paths call Trixi's pointwise functions unchanged and agree with Trixi's `rhs!` to round-off
    (Float64, $<= 4 dot 10^(-13)$).
]

= Uniform refinement (E29)

== Uniform meshes: connectivity costs nothing

1.57 M elements (25 M nodes), time per RK step, Float32:

#table(
  columns: (2.4fr, auto, auto),
  [], [*unstructured (24 trees)*], [*structured (brick)*],
  [A40, Trixi's KA kernels], [≈ 37 ms], [≈ 37 ms],
  [A40, array code, gather], [33.2 ms], [36.9 ms],
  [A40, array code, tree blocks], [28.1 ms], [30.5 ms],
  [V100, Trixi's KA kernels], [≈ 49 ms], [≈ 46 ms],
  [V100, array code, gather], [31.9 ms], [31.5 ms],
  [V100, array code, tree blocks], [19.6 ms], [19.5 ms],
  [v5e, array code, gather], [out of memory#super[a]], [out of memory#super[a]],
  [v5e, array code, tree blocks], [46.7 ms], [—],
  [v5e, array code, slices (`faces`)], [—], [27.2 ms],
  [v5e, one Pallas kernel per RK stage], [*9.30 ms*], [*7.11 ms*#super[b]],
)

#[
  #set text(size: 15pt)
  - With the same tree-block layout, the unstructured and the brick mesh take the same time (within
    1%) on both XLA and Pallas. The unstructured connectivity costs only the gather between trees:
    96 indices, each a whole tree face.
  - What is slow on the TPU is one gather per element face (25–40× slower than slices at 393 k
    elements). On both GPUs the same gather code is faster than Trixi's own kernels.
]

#small[
  #super[a] 22 GB of temporaries; the v5e has 16 GB. #super[b] One block for the whole brick; with
  24 tree blocks also 9.30 ms.
]

= Nonuniform refinement and mortars (E30)

== Mortars between trees of different levels

#grid(
  columns: (1.1fr, 1fr),
  gutter: 1em,
  [
    #set text(size: 14pt)
    Trees are grouped by level; each group's state is one array
    $(n, n, T_g, m_g, m_g)$. A tree face meets

    - the boundary: Dirichlet values,
    - a tree of the *same* level: one gather of whole tree faces (E29),
    - a *coarser* tree: the fine face takes the L2 projection of the coarse face (Trixi's
      `prolong2mortars!`), from the *same* gather,
    - a *finer* tree: the coarse face takes $-2 times$ the reverse projection of the fine side's
      fluxes, gathered from the finer group. The mortar flux is computed once, on the fine side.

    With Gauss–Lobatto nodes the upper projection is the lower one reversed, so a tree face that
    runs the other way is handled by reversing the whole projected face. As in E29, each tree face
    needs a single "same/reversed" flag.
  ],
  [
    #set text(size: 14pt)
    ```julia
    # fine side: coarse faces projected
    # onto the twice finer face (n 2m, T)
    PL = Fl * reshape(F, n, :)
    PU = Fu * reshape(F, n, :)
    # (l, half, element along the face)
    proj = cat(PL, PU; dims = 2)

    # coarse side: fine fluxes gathered,
    # reverse projected
    G = reshape(fine_flux, n, 2, :)
    -2 .* (Rl * G[:, 1, :] .+ Ru * G[:, 2, :])
    ```
    #small[
      *Mortar*: Trixi's coupling across a face between elements of different size. With the 2:1
      balance of p4est, one large face meets two small faces in 2D.
    ]
  ],
)

== Correctness, and a CFL number that is too large

#table(
  columns: (2.6fr, 1.6fr),
  [*Check*], [*Result*],
  [`rhs!` vs Trixi, Float64, all four meshes, gather and multi-level tree blocks], [$<= 4.1 dot 10^(-13)$],
  [whole simulation to $t = 0.2$, Float64, CPU], [$<= 1.5 dot 10^(-11)$],
  [whole simulation, Float32, CFL 0.7: v5e, A40 and CPU, all paths], [#ok all within test tolerance,
    same number of steps as Trixi],
  [whole simulation, Float32, CFL 1.4], [#no 3 of 4 meshes off by up to 100% (linf)],
)

#[
  #set text(size: 15pt)
  - The conforming flag elixir uses CFL 1.4. With mortars this is at the stability limit: Trixi's
    own Float64 solution on the locally refined mesh has a 14× larger linf error than with CFL 0.7,
    and Float32 round-off grows into an O(1) difference. Gather and tree blocks behave the same, and
    Float64 agrees with Trixi to $10^(-12)$.
  - With CFL 0.7, the value of Trixi's own nonconforming flag elixir
    (`elixir_advection_amr_unstructured_flag.jl`), everything passes. The timings use a fixed time step
    and are not affected.
]

== Speed on the TPU: per-tree levels as fast as uniform meshes

983 k elements (15.7 M nodes, $L = 7$), v5e, Float32:

#table(
  columns: (2.6fr, auto, auto, auto),
  [], [*`rhs!`*], [*RK step*], [*per node and step*],
  [gather, per-tree levels, unstructured / brick], [78.7 / 72.5 ms], [436 / 405 ms#super[a]], [26–28 ns],
  [gather, local refinement, unstructured / brick], [79.0 / 72.7 ms], [—], [—],
  [*multi-level tree blocks*, unstructured / brick], [*2.92 / 2.97 ms*], [*17.0 / 17.1 ms*], [*1.08 ns*],
  [for comparison: uniform tree blocks, 1.57 M elements (E29)], [10.6 ms], [46.7 ms], [1.86 ns],
  [for comparison: uniform, one Pallas kernel per RK stage (E29)], [—], [9.30 ms], [0.37 ns],
)

#[
  #set text(size: 15pt)
  - Per-tree levels: the tree blocks with mortars are *25× faster* than the gather (`rhs!`).
    Unstructured and brick still take the same time.
  - The mortars cost nothing measurable: per node, the multi-level mesh is even faster than the
    uniform one (unexplained so far, see next steps).
  - Local refinement inside the trees: only the gather works, and it is as slow as the gather on the
    per-tree mesh (245 k elements: 72.5 vs 72.4 ms per step).
]

#small[#super[a] One program for the whole time loop; with host loops (best for the gather at 245 k
  elements) about 5 × `rhs!`.]

== The same code on GPUs (A40, V100)

983 k elements ($L = 7$), time per RK step, Float32:

#table(
  columns: (2.4fr, auto, auto, auto),
  [], [*A40*], [*V100*], [*v5e*],
  [gather, per-tree levels (unstructured)], [19.6 ms], [17.5 ms], [≈ 400 ms],
  [gather, local refinement (unstructured)], [19.8 ms], [17.5 ms], [—],
  [multi-level tree blocks (unstructured)], [12.9 ms], [*9.76 ms*], [17.0 ms],
  [multi-level tree blocks (brick)], [14.0 ms], [9.81 ms], [17.1 ms],
)

#[
  #set text(size: 14pt)
  - On GPUs the gather is cheap: tree blocks are only 1.5–1.8× faster. *Local refinement on a GPU
    needs nothing new*; on a TPU it needs a new data layout (next slide).
  - The array code follows memory bandwidth (V100 900 GB/s, A40 696 GB/s); Trixi's own kernels do
    not: at 1.57 M elements (E29) one `rhs!` takes 3.3 vs 5.1 ms for the array code (V100 vs A40), but
    9.8 vs 7.4 ms for Trixi's KA kernels.
  - Cost per step with XLA alone: the A40 (\$0.59/h) is cheapest; an on-demand V100 on GCP (about
    \$2.9/h) costs 3.7× the A40 and 1.4× the v5e (about \$1.20/h). The TPU wins only with Pallas
    kernels (E26–E29), which do not have mortars yet.
  - Trixi's GPU (KernelAbstractions) path does not support mortars: no Trixi GPU baseline here.
]

= 3D (E31)

== The same test in 3D

#[
  #set text(size: 15pt)
  - *Elixir*: `p4est_3d_dgsem/elixir_advection_unstructured_curved.jl`: linear advection in
    $[-1, 1]^3$ with a curved mapping, Dirichlet boundaries, polynomial degree 3, weak form, Float32.
  - *Unstructured*: its Abaqus mesh, 68 trees. *Structured*: the same mapping on a
    `P4estMesh((4, 4, 4))` brick, 64 trees. 68 trees do not form a brick, so the brick has 6% fewer
    elements and I compare times *per node*.
  - *Refined* (gather only): half of the trees once more, or half of every tree once more, as in
    E30. In 3D each mortar has 4 small faces. With mortars I use CFL 0.6 (the elixir uses 1.2).
  - Same domain (volume 8.0013 vs 8.0008), but the unstructured element volumes vary by 16× (brick:
    1.5×), so it needs smaller time steps (11 vs 3 steps to $t = 0.1$).
]

#table(
  columns: (2.6fr, 1.6fr),
  [*Check*], [*Result*],
  [`rhs!` vs Trixi, Float64, CPU: gather (all 6 meshes, up to 566 mortars), tree blocks (7 face
    orientations), slices], [$<= 1.3 dot 10^(-12)$],
  [whole simulation to $t = 0.1$: Float32 on the v5e vs Trixi Float64, gather and tree blocks],
  [#ok all within test tolerance, same number of steps],
)

== 3D speed on the TPU: unstructured = structured with tree blocks

$L = 4$: 279 k / 262 k elements (17.8 / 16.8 M nodes), v5e, Float32:

#table(
  columns: (2.2fr, auto, auto, auto),
  [], [*`rhs!`*], [*per node*], [*RK step*#super[a]],
  [*tree blocks*, unstructured / brick], [*23.1 / 21.9 ms*], [*1.30 / 1.31 ns*], [*115.9 / 109.6 ms*],
  [gather, unstructured / brick], [89.1 / 63.3 ms], [5.0 / 3.8 ns], [300.0 / 185.5 ms],
  [slices (`faces`), brick only], [11.9 ms], [0.71 ns], [68.8 ms],
)

#[
  #set text(size: 15pt)
  - With tree blocks the unstructured and the brick mesh take the same time per node, as in 2D.
  - The gather is only 2.9–3.9× slower than tree blocks (2D: 24–27×). A possible reason, not
    verified: a 3D element face has 16 nodes (2D: 4), so each gather index reads 4× more data.
  - Mortars cost nothing measurable: at $L = 3$ the refined meshes take 4.3–4.6 ns per node and
    `rhs!` with the gather (unstructured), the uniform mesh 4.2 ns.
  - Not explained yet: tree blocks are 1.8× slower than slices on the brick, and a 3D RK step costs
    3.5–6× more per node than in 2D (1.86 ns E29, 1.08 ns E30).
]

#small[
  #super[a] Fastest way to run the time loop: host loop per RK stage (tree blocks), per RK step
  (gather); slices: one program for 10 steps.
]

= Summary and next steps

== Answer: no hard limit, but the layout matters on TPUs

#table(
  columns: (2fr, 1.1fr, 1.1fr, 1.6fr),
  [*Mesh*], [*GPU, XLA*], [*v5e, XLA*], [*v5e, Pallas*],
  [unstructured, uniform], [#ok], [#ok tree blocks], [#ok (E29)],
  [unstructured, per-tree levels (mortars between trees)], [#ok], [#ok multi-level tree blocks],
  [#warn mortars not yet in the kernel],
  [local refinement inside trees (AMR)], [#ok gather], [#warn gather 24–27× slower (`rhs!`, 2D)], [#no needs block layout],
)

#[
  #set text(size: 15pt)
  - On a TPU the cost is set by the *number of gather indices*, not by whether the mesh is unstructured.
    Whatever can be grouped into large regular blocks (trees, or levels of trees) runs at slice speed,
    mortars included. The same holds in 3D (E31), where the per-element gather is much less
    expensive (2.9–3.9× slower than tree blocks).
  - True AMR refines inside the trees, so the blocks must be smaller and fixed in size, for example
    16 × 16 elements: slices inside a block, block faces gathered, mortars between blocks of
    different levels. E30 already has all of these operations; what is new is the number of blocks.
    The open question is the gather: a 16 × 16 block face has 64 nodes (256 B), while a gather is
    efficient on a TPU only above about 1 KiB per index (E6).
]

== Next steps

#[
  #set text(size: 16pt)
  + *Block layout for AMR*: fixed-size element blocks with mortars between them; measure how the
    time depends on the block size on the v5e and a GPU. \
    #small[_Why_: local refinement inside a tree (real AMR) still needs the per-element gather: `rhs!` 24–27×
    slower than tree blocks on the v5e (L = 7). With blocks, slices work again and only block-to-block faces need a gather;
    the TPU charges per gather index, so larger blocks should be cheaper.]
  + *Mortars in the Pallas kernel*: the per-tree-level mesh with one kernel per RK stage, as in E29. \
    #small[_Why_: mortars exist only in the XLA code, where a step costs 2.7× more on the v5e than on
    an A40. The fused Pallas kernel was much faster in E29, so this is needed for a fair comparison.]
  + *Profile*: why is the multi-level mesh faster per node than the uniform one (v5e 0.19 vs
    0.34–0.42 ns per node and `rhs!`)? \
    In 3D: why are tree blocks 1.8× slower than slices, and why does a node cost 3.5–6× more than in
    2D? \
    #small[_Why_: the multi-level mesh should be slower, not faster. The uniform tree-block path may
    be leaving speed on the table, so structured and unstructured meshes might both get faster. For
    3D my guess is the layout: the last array dimension is the number of trees (64 or 68), not a
    multiple of 128, so the TPU pads it.]
]

// TODO: private experiment repository
// #small[
//   Code: `experiments/e12_p4est_array.jl`; notes: `notes/2026-10-29-e29-…` and
//   `notes/2026-11-30-e30-…` in the private experiment repository.
// ]
