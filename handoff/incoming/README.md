# Incoming patches

Drop the coding AI's unified diff here, e.g. `T1.patch`, then run:

```
powershell -ExecutionPolicy Bypass -File scripts\review_patch.ps1 -Patch handoff\incoming\T1.patch
```

The script creates a temporary worktree, applies the patch, runs cargo check,
the pixel tests, and renders `handoff\characters\preview\after.png`.
Nothing is merged automatically.

