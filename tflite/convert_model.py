import os
import sys

# Patch numpy.load to allow pickle
import numpy as np
_orig_load = np.load
np.load = lambda *a, **kw: _orig_load(*a, **{**kw, "allow_pickle": True})

# Robust patch for tf_keras compatibility with TF 2.22+
import tensorflow as tf
for mod in [tf, getattr(tf, 'compat', None), getattr(getattr(tf, 'compat', None), 'v2', None), getattr(tf, '_api', None), getattr(getattr(tf, '_api', None), 'v2', None)]:
    if mod is not None:
        if not hasattr(mod, '__internal__'):
            mod.__internal__ = type('internal', (), {})()
        if not hasattr(mod.__internal__, 'register_load_context_function'):
            mod.__internal__.register_load_context_function = lambda *a, **kw: None

import argparse
from pathlib import Path
import onnx2tf.onnx2tf as o2t
o2t.download_test_image_data = lambda *a, **kw: np.zeros((1, 512, 512, 3), dtype=np.float32)

def convert_model(model_key: str, out_dir: str = "tflite/out"):
    out_path = Path(out_dir)
    onnx_file = out_path / f"{model_key}.onnx"
    if not onnx_file.exists():
        raise FileNotFoundError(f"ONNX file not found: {onnx_file}")
    
    saved_model_dir = out_path / f"out_{model_key}"
    saved_model_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Running onnx2tf convert() for {model_key} (this may take several minutes)...")
    o2t.convert(
        input_onnx_file_path=str(onnx_file),
        output_folder_path=str(saved_model_dir),
        copy_onnx_input_output_names_to_tflite=True,
        non_verbose=True,
    )
    
    tflite_files = list(saved_model_dir.glob("*.tflite"))
    print(f"Found TFLite files: {tflite_files}")
    
    f32_dest = out_path / f"{model_key}_float32.tflite"
    f16_dest = out_path / f"{model_key}_float16.tflite"
    
    for tf_file in tflite_files:
        name_lower = tf_file.name.lower()
        if "float16" in name_lower or "f16" in name_lower or "_f16" in name_lower:
            tf_file.rename(f16_dest)
            print(f"Renamed {tf_file.name} -> {f16_dest.name}")
        elif "float32" in name_lower or "f32" in name_lower or "_f32" in name_lower:
            tf_file.rename(f32_dest)
            print(f"Renamed {tf_file.name} -> {f32_dest.name}")
            
    # Fallback renaming
    remaining = list(saved_model_dir.glob("*.tflite"))
    for tf_file in remaining:
        if not f32_dest.exists():
            tf_file.rename(f32_dest)
            print(f"Renamed remaining {tf_file.name} -> {f32_dest.name}")
        elif not f16_dest.exists():
            tf_file.rename(f16_dest)
            print(f"Renamed remaining {tf_file.name} -> {f16_dest.name}")

    # Verify input tensor shape
    for dest, dtype_name in [(f32_dest, "float32"), (f16_dest, "float16")]:
        if dest.exists():
            interpreter = tf.lite.Interpreter(model_path=str(dest))
            interpreter.allocate_tensors()
            details = interpreter.get_input_details()
            shape = details[0]["shape"]
            print(f"[{model_key} {dtype_name}] TFLite input shape: {shape}, dtype: {details[0]['dtype']}")
            if len(shape) == 4 and shape[0] == 1 and shape[3] == 3:
                print(f"--> [PASS] Input shape is correct NHWC [1, H, W, 3]")
            else:
                print(f"--> [WARNING/FAIL] Input shape is NOT [1, H, W, 3]! Got {shape}")
        else:
            print(f"--> [WARNING] {dest.name} not found!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=str, help="Model key")
    args = parser.parse_args()
    convert_model(args.model)
