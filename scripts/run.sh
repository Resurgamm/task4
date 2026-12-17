set -eu

python -m unittest discover -s tests
for split in development formal-30; do
  for mode in event off periodic dense dense_off; do
    REPAIR=$mode python -m nav run --strategy strategies/independent.py --model owlvit --steps 30 --calls 30 --tasks configs/$split.json --out runs/independent-$mode-$split --teammate-reproduction examples/collision-replay/manifest.json
  done
done
python -m scripts.audit_independent
