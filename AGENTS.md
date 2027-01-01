# Working with Four Depth Heads

Read [README.md](README.md) for the three supported checkpoints. Use [INFERENCE.md](INFERENCE.md) for model revisions, [DATA.md](DATA.md) for the clip format and [TRAINING.md](TRAINING.md) for the loss and schedule. Commands below assume the repository root.

## Start small

1. Check Python 3.11+, PyTorch and CUDA availability. Install this package with `python -m pip install -e .`. Choose only the upstream package needed for the task.
2. Run `python -m unittest discover -s tests`. Use `python -m omega_recipe.sample_data demo examples/clips` once in a fresh folder, then `python -m omega_recipe.sample_data check examples/clips`.
3. Use `python -m omega_recipe.download loopmap` or substitute `omega` or `dp2`. Upstream weights require separate access. Read [NOTICES.md](NOTICES.md). Keep user data, checkpoints, credentials and machine-specific paths out of commits.
4. For GPU checks, run the inference and benchmark commands with the same RGB input. If the teacher is available, use a two-step training run with the generated clips in a fresh output directory. Report the model, input shape, precision, GPU and checks actually performed.

## Code map and invariants

- `frozen.py` and `depthpro.py` capture frozen decoder features. Heads share shapes but differ in their input basis. Validate the backbone tag. Reset the first 256 stem channels only during cross-backbone transfer from Omega.
- `model.py` defines the mixture and candidate scoring. `adapters.py` applies continuous corrections. Preserve candidate ordering across depth, probability and width. The selected candidate maximizes the mixture density evaluated at each predicted mean.
- `infer.predict_native` preserves the upstream output contract for one clip. `infer.predict` exposes diagnostics. Preserve Omega confidence and camera tensors. Keep internal placeholder channels out of public confidence outputs. DP2 inverse depth uses focal length divided by image width times inverse metric depth.
- `teacher.py` reads the sharp clip. `objective.py` aligns GT and teacher to the frozen student before supervision. `train.py` applies the student blur and doubles edge weights for the final DP2 stage only.
- `benchmark.py` checks field and tensor compatibility, then measures alternating native and adapted calls. Compare matched grids and report variations in scene content or LoopMap iteration count when relevant.
- Keep the three published readouts and the SHA-256 manifest synchronized. Use procedurally generated data for tests. Never treat an unchanged tensor shape as proof that a head matches its backbone.
