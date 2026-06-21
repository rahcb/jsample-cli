# jsample-cli

Draw a seeded sample from a JSONL dataset and print the label balance. Add
`--split-dir` to cut the sample into train, valid, and test files.

python src/jsample.py data.jsonl --n 500 --seed 42 --out sample.jsonl

```
read 4210 records, sampled 500 (seed 42)
positive            271 54.20% #############
negative            229 45.80% ###########
```

Splits use `--valid-ratio` and `--test-ratio`, applied after sampling.
Records without the label field are counted as `<missing>`.
Run the tests with `python -m unittest discover -s tests`.
