# Theory notes

Non-dimensional throughout: chord *c* = 1, free-stream speed *V* = 1, Re = Vc/ν.

## 1. Linear-strength vortex panel method

The airfoil contour is replaced by *N* straight panels, ordered clockwise from the trailing edge (lower surface → leading edge → upper surface). Each panel carries a vortex sheet whose strength γ varies linearly between the values at its two end nodes, so there are *N* + 1 unknowns γ₁ … γ_{N+1}.

**Boundary condition.** At each panel midpoint (control point) *i*, the velocity normal to the surface must vanish:

  Σⱼ A^n_ij γⱼ + V sin(α − θᵢ) = 0,  i = 1 … N

where θᵢ is the panel angle and A^n_ij is the normal velocity induced at *i* by a unit linear vortex distribution attached to node *j* (closed-form integrals, Kuethe & Chow / Katz & Plotkin §11.4).

**Kutta condition.** The flow must leave the sharp trailing edge smoothly, so the vortex strength there is zero: γ₁ + γ_{N+1} = 0. This is the (N+1)-th equation and is what fixes the circulation — without it the potential-flow problem has infinitely many solutions.

**Outputs.**
- Surface tangential velocity: V_t,i = V cos(α − θᵢ) + Σⱼ A^t_ij γⱼ
- Pressure: Cp = 1 − (V_t / V)² (Bernoulli)
- Lift: Kutta–Joukowski, L′ = ρ V Γ with Γ = ∮ γ ds → Cl = 2Γ / (Vc)
- Moment about c/4 by integrating the pressure forces.

**Why it works for lift but not drag.** In 2D potential flow the drag is exactly zero (d'Alembert's paradox). Drag needs viscosity → boundary layer.

## 2. Exact reference: Kármán–Trefftz airfoil

A circle in the ζ-plane passing through ζ = 1 is mapped to an airfoil by

  z = k [(ζ+1)^k + (ζ−1)^k] / [(ζ+1)^k − (ζ−1)^k],  k = 2 − τ/π

(τ = trailing-edge angle; k = 2 gives the Joukowski map). The flow around a circle with circulation is known analytically; the Kutta condition gives Γ = 4πRV sin(α − β). Because conformal maps preserve potential flow, the airfoil's surface velocity is w_circle / (dz/dζ) — an *exact* Cp and Cl to test the panel code against.

## 3. Integral boundary layer

Momentum integral equation (von Kármán):

  dθ/ds = Cf/2 − (H + 2) (θ/Uₑ) dUₑ/ds

with θ the momentum thickness, H = δ*/θ the shape factor and Cf the skin-friction coefficient. Two unknowns (θ, H) need one more equation — this is what the different methods supply.

**Thwaites (laminar).** Integrating an approximate form of the equation gives

  θ² Uₑ⁶ = 0.45 ν ∫₀ˢ Uₑ⁵ ds

and the pressure-gradient parameter λ = θ² (dUₑ/ds) / ν sets H(λ) and the wall shear l(λ) (Cebeci–Bradshaw fits). λ < −0.09 ⇒ laminar separation. At the stagnation point Uₑ ≈ ks, giving θ² = 0.075ν/k.

**Michel (transition).** Transition is predicted when

  Re_θ > 1.174 (1 + 22 400 / Re_x) Re_x^0.46.

Empirical, valid for low free-stream turbulence (e.g. a quiet wind tunnel or flight).

**Head (turbulent).** Adds an entrainment equation for the mass flow drawn into the layer:

  d(Uₑ θ H₁)/ds = Uₑ · 0.0306 (H₁ − 3)^−0.6169

with H₁(H) from Head's correlation and Cf from Ludwieg–Tillmann:

  Cf = 0.246 · 10^(−0.678 H) · Re_θ^−0.268.

H > 2.4 ⇒ turbulent separation. Integrated with 4th-order Runge–Kutta along the panel stations.

**Squire–Young (drag).** Profile drag is the momentum deficit of the wake far downstream; Squire & Young relate it to the trailing-edge values:

  Cd = 2 θ_TE (Uₑ,TE / V)^((H_TE + 5)/2),

summed over upper and lower surfaces.

## 4. What the numbers mean

- Laminar boundary layers have ~3–5× lower skin friction than turbulent ones. Keeping transition aft (e.g. lower surface of a cambered section at positive α) lowers drag.
- Increasing α moves the suction peak forward and steepens the adverse pressure gradient on the upper surface → transition moves forward → drag rises. This is visible in the polar.
- A trip at 5 % chord (e.g. a roughness strip, or a dirty leading edge) raises NACA 0012 drag at Re = 3 × 10⁶ by about 40 % in this model.
