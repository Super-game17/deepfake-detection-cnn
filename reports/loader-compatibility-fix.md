# Ensemble loading in the running app

The selected checkpoint uses the `ensemble` format. The current checkpoint loader supports it, but the already-running Streamlit process retained an older imported loader. That older function passed `ensemble` to the single-backbone factory, producing `Unknown architecture: ensemble. Choose resnet50 or convnext_tiny.` Fresh-process checks had not exposed this deployment mismatch.

The app now checks the inference helper API before binding its imports. It refreshes incompatible local modules and their dependents in dependency order, including the heatmap and video helpers. Compatible modules remain loaded, and model caching remains enabled. The runtime API version also participates in result/model cache keys so results from an earlier runtime are invalidated. This recovery does not require terminating the server, altering checkpoints, or retraining.

Regression tests cover compatible-module reuse, recovery from the exact legacy exception, an ensemble checkpoint round trip after recovery, and the real app entry point analyzing an upload with the stale loader preinstalled. The full suite passes 50 tests.

A separate actual-weight Streamlit integration check also started with all four helper modules marked stale and the legacy loader installed. It analyzed the original two-face image successfully in 0.53 seconds, repeated analysis in 0.18 seconds, generated a real heatmap, and preserved both scores across reruns. These timings exclude Python/app startup. Scores remained 10.7% and 23.0%; correcting the loader does not resolve the known detection miss.

The existing server health endpoint returned HTTP 200. A fresh browser view showed the retrained model selected. Browser upload automation timed out before an end-to-end upload could be verified there; the successful upload/analysis check above used Streamlit's actual AppTest runner with the real file and selected weights.
