# Test Status

Validated on 2026-06-27:

- `python -m unittest discover -s tests -v`: PASS (4 tests)
- Python compile check for `tools/` and `tests/`: PASS
- Synthetic scheduler integration test: PASS, selected split 7
- No checkpoint or ONNX model is included in the repository archive

Hardware-dependent ONNX execution and SSH orchestration must be validated on the target Raspberry Pi nodes.
