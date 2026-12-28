# Distribution notes

The original Open Weight Harness source, examples and documentation are released under the [MIT license](LICENSE). Keep that license with copies of the software. The `open_weight_harness`, `owh`, `weightloom`, `wsp_studio`, `wsp` and `lightweight` modules are included for use by Open Weight Harness. The original Weightloom copyright notice is retained. The command aliases and the `owh_*` tool names keep existing clients working.

The distribution includes synthetic classroom examples. It includes no pretrained checkpoint, third-party training corpus, external evaluator, provider credentials or llama.cpp executable. Package managers install dependencies under their respective licenses. Check the terms for any models, data or runtimes you supply before using or sharing them.

The optional [handwritten digit example](studio/docs/digits.md) takes a user-supplied copy of E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI Machine Learning Repository (1998), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The example selects a subset, renders block counts on 8 × 8 grids and adds removal requests, predictions and weight comparisons. Give credit and describe those changes if you distribute the adapted examples.

Open Weight Harness runs locally. Output files may include inputs, scores, model parameters or information about individual examples. The MIT license for the code does not grant rights to distribute someone else's data.
