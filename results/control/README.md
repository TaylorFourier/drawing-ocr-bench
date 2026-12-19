# Subnormal-weight control

This is a separate run on the same 180 crops. The only model modification was zeroing 197,046 nonzero subnormal float32 initializers in a temporary copy of PP-OCRv6 Medium. OpenOCRv2 was repeated with its original weights.

Join predictions to the baseline by crop ID. Neither recognizer changed its decoded strings in this sample. The measurements do not compare logits. See the [experiment protocol](../../README.md) and [control script](../../control.py).
