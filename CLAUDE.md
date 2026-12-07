# hybrid-bo

Bayesian optimization of partially known systems with hybrid models
([arXiv 2603.11199](https://arxiv.org/abs/2603.11199)): minimize `f(x, y, u)` subject to
known equations `0 = g(x, y, u)` and unknown equations `y = h(x, u)`, which a GP learns.

Keep it small. It has one maintainer. The library fits GPs with CasADi and solves a
`HybridNLP` once, by `hb.SAA` or `hb.Exact`, for an objective from `hb.obj`; the user
writes the loop (see README.md). Prefer deleting code to adding it, and report the net
lines of a change.

```bash
pixi run -e dev test                      # pytest, seconds
pixi run -e dev test --update-baselines   # only when results are meant to change
pixi run -e dev check                     # ruff lint (--fix), format, ty
pixi run -e dev docs                      # API docs
```

`tests/test_regression.py` compares a plain loop with `tests/data/regression/*.json`.

- Write for a scientist reading the code: names from the paper, and long functions that
  read like the math rather than helpers that hide it.
- Frozen dataclasses for data. Methods are welcome when they read like a property or return
  a new value (`data.incumbents`, `fitted.predict(X)`). Nothing mutates: no void `gp.fit()`.
  Randomness is an explicit `rng`.
- Rows are points: a point is `(n,)`, a set is `(n_points, n)`, `f` is `(n_points,)`.
- Every function gets a docstring: what it takes, what it returns, and at most one short
  line on what it does. No implementation narration, no notes on how other modules use it.
  American spelling.

Decisions to keep, so they aren't undone:

- `h` is not part of the problem: its form exists only in a user's oracle, and the library
  always solves `g` for the unmeasured states.
- A dataset measures exactly P of x and y, the same ones in every row, as a dict
  `{Var: (n,)}`, and `g` is solved for the rest. More than P (an overdetermined,
  least-squares fit) is cut.
- The configuration c is what the system depends on but no one chooses, such as a
  catalyst's weight as it depletes: known for each experiment, never chosen (that is
  u), never solved for (that is x). g, f and the GPs may all read it, so h is
  h(x, u, c). `solve` takes one c for all scenarios. Every `c` defaults to None, so a
  problem without one never mentions it. (Removed in 0.4.0 and restored in 0.5.0, by
  the team's decision both times.)
- A whole block (u, c) is passed as an array; a chosen subset (`measured`) as a dict.
- `surrogate` is required on `solve`, not on `HybridNLP`, so data can be built before any
  GP exists. It is a list of `FittedGP`, one per unknown state, each recording its
  `inputs` and `output`.
- Equations are callables traced once by CasADi, for exact derivatives. No finite
  differences.
- GPs are data: frozen dataclasses from a closed set of kernels, each holding its own math
  as methods. No custom kernels.
- A default may set how hard we search, never what we search for: `temperature` and
  `noise_std` are required.
- The library has no loop or runner. The user writes the loop and the measurement.
- Figures evaluate the problem over a grid from the stored solution, so they
  show what was minimized, on the solver's branch.

## Pull requests and releases

There is no CI: `test` and `check` above are the only checks, so run both before a PR.
The maintainer merges.

- A PR is one change, on a branch from `main`. Its body says why, then what changed,
  with each breaking change marked **Breaking:** and how to update. It ends with the
  results: how many tests pass, whether the baselines changed (and why, if so), and
  the net lines of `src` and `tests`, with docs counted separately.
- A change users can see gets an entry under `## Unreleased` in CHANGELOG.md.
- Before 1.0, a release with a breaking change bumps the minor version.
- A release is a PR titled "Release X.Y.Z" on a branch `release-X.Y.Z`. It sets the
  version in `pyproject.toml`, renames `## Unreleased` to `## X.Y.Z (YYYY-MM-DD)` under a
  summary line that names what breaks, and points the README's three pinned installs at
  `@vX.Y.Z`. Once it merges, tag its merge commit `vX.Y.Z` (a lightweight tag), push the
  tag, and make the release with that CHANGELOG section as the notes:

  ```bash
  awk '/^## X.Y.Z/{f=1;next} /^## /{f=0} f' CHANGELOG.md | awk 'NF{p=1} p' > notes.md
  gh release create vX.Y.Z --verify-tag --title X.Y.Z --notes-file notes.md
  ```

  Never use GitHub's default notes or `--notes-from-tag`: v0.3.0 went out with only its
  merge commit message.
- Projects that pin a release, such as jj2249/hybrid-bo-flash-demo, move to a new one in
  their own PR, and are rerun to check they still work.
