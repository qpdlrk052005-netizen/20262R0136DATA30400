"""Local-only installation check. Does not open course data or call APIs."""
import importlib
import platform
import sys

print('Python:', sys.version.split()[0])
print('OS:', platform.platform())
for module in ('numpy', 'pandas', 'scipy', 'sklearn', 'rank_bm25', 'tqdm', 'matplotlib', 'kaggle', 'sentence_transformers'):
    try:
        mod = importlib.import_module(module)
        print(f'{module}: OK ({getattr(mod, "__version__", "version not exposed")})')
    except Exception as exc:
        print(f'{module}: FAILED ({type(exc).__name__}: {exc})')
try:
    import torch
    print(f'torch: {torch.__version__}')
    print(f'CUDA available: {torch.cuda.is_available()}')
    if torch.cuda.is_available():
        print(f'GPU: {torch.cuda.get_device_name(0)}')
        print(f'GPU VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GiB')
except Exception as exc:
    print('torch: FAILED', type(exc).__name__, str(exc))
