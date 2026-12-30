# Agreement and shared errors among open-weight language models on the Japanese Medical Licensing Examination

Code and data for the preprint *How informative is a second language model’s answer? Agreement and shared errors among open-weight models on a medical licensing examination* (Wada A, Akashi T, Irie R, Amano M, Kamagata K).

Eighteen configurations of open-weight models answered all 400 questions of the 116th Japanese Medical Licensing Examination. No model saw the answers of another. This repository contains their extracted answers and the code that produces the tables and figures of the paper.

## What is not here

- **Examination text, answer key and examinee statistics.** They come from [IgakuQA](https://github.com/jungokasai/IgakuQA), which does not state a license, so they are not redistributed. The scripts read them from your own copy. The exceptions are short phrases that the code needs: `data/input_corrections.json` contains two short phrases from the examination, which mark where a figure reference was restored, and `code/answer_parser.py` contains the wording of a rounding instruction. The few values printed in the paper's tables (for example Table S13) also appear in `tables/`. Figure S2 plots examinee accuracy for each question without question numbers.
- **Images.** No image was given to the models.
- **Complete model responses.** Some of them repeat the examination text. They are available from the corresponding author on reasonable request. `results/reevaluation/missing_image_statements.csv` was made from them and contains no response text.

## Reproduce the tables and figures

Python 3.9 or later. This takes less than a minute.

```bash
git clone https://github.com/jungokasai/IgakuQA.git
git -C IgakuQA checkout 2bc4c3d159cf5505f6253d24a909fbd53237e239
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python code/analyze.py         # tables/ and results/analysis.json
python code/make_figures.py    # figures/
git status --short             # no change to tables/ or results/ means the numbers were reproduced
```

If IgakuQA is stored elsewhere, set `IGAKUQA_DIR` to its location.

The files in `tables/` have the same names as the tables of the paper. Table 1 has two files, one for each panel. Table S3 is based on `data/configurations_screened.csv`, and Table S8 on `results/original_screen/later_examinations.csv`. Tables S1 and S18 describe the methods and are only in the paper.

## Evaluate another model

```bash
python code/prepare_data.py                                   # restores the case histories
python code/run_model.py --model <identifier> --probe         # which output limit applies
python code/run_model.py --model <identifier> --name my-model --max-tokens 8192
python code/score_responses.py my-model
```

`prepare_data.py` rebuilds every request and compares it with the hash recorded when the study was run. `run_model.py` works with any server that offers the OpenAI chat completions interface. The study used LM Studio 0.4.25 with one model loaded, one request at a time and a context length of 16,384 tokens.

`prepare_data.py`, `run_model.py`, `answer_parser.py` and `score_responses.py` are shorter versions of the programs used in the study. The requests they build have the same hashes as those sent in the study, and their scoring gives the same result for all 7,200 stored responses. `run_model.py` itself was not used to obtain the published results.

## Contents

| Path | Contents |
|---|---|
| `results/reevaluation/scored_answers.csv` | Extracted answer and correctness, 18 configurations × 400 questions |
| `results/reevaluation/missing_image_statements.csv` | Whether a response said that the image was missing, 18 configurations × 104 questions that refer to an image (Supplementary S6.9) |
| `results/original_screen/item_results.csv` | Selected options and correctness in the original screen, 40 configurations × 400 questions |
| `results/original_screen/later_examinations.csv` | Accuracy on the 119th and 120th examinations with the original procedure (Table S8, which explains three questions with wrong options and one answer-key difference) |
| `results/analysis.json` | Numbers that are quoted in the text but not in a table |
| `tables/`, `figures/` | Output of the scripts |
| `data/configurations_*.csv` | Configurations: re-evaluated (18), original screen only (22), and all that were screened (62) |
| `data/input_corrections.json` | Linked questions, restored references to figures, numeric questions, and questions that refer to an image |
| `data/settings.json` | Prompt, output limits, software and hardware |
| `data/request_sha256.csv` | Hash of the request sent for each question |
| `data/model_file_hashes.json` | SHA-256 of every model file |
| `data/original_file_hashes.json` | SHA-256 of the study's original records, which contain local paths and are not included |

### Columns of `scored_answers.csv`

| Column | Meaning |
|---|---|
| `status` | `ok`, `truncated` (output limit reached), `empty_content`, or `parse_invalid` (no accepted answer form). All but `ok` count as incorrect. |
| `finish_reason` | As reported by the server |
| `parse_rule` | Rule in `answer_parser.py` that accepted the answer |
| `answer` | Selected options, or a number for the three numeric questions. Empty unless `status` is `ok`. |
| `correct` | 1 or 0 |

### Columns of `missing_image_statements.csv`

| Column | Meaning |
|---|---|
| `final_answer_characters` | Length of the final answer. 0 means that there was none. |
| `final_answer_statement` | 1 if the final answer said that the image was missing or could not be seen |
| `reasoning_returned` | 1 if the server also returned reasoning text |
| `reasoning_statement` | 1 if the reasoning text said so |

`code/find_missing_image_statements.py` made this file by searching the complete responses for fixed text patterns, so it can miss other wordings. To use the program on your own responses, run `python code/find_missing_image_statements.py my-model`. The paper uses the 102 questions that have examinee statistics. The corresponding author also read the 11 final answers mentioned at the end of S6.9. The result of that reading is not in this file.

### Questions scored differently in the official examination

Four questions were excluded from official scoring (116A34, 116B43, 116C36 and 116D64), and four combinations of answers were accepted for 116A71. Here all 400 questions are scored with the IgakuQA key. IgakuQA has no examinee statistics for these five questions, so the 395-question analyses leave them out.

IgakuQA words 116A71 differently from the examination booklet, and the last option of 116D39 is 1 instead of 100%. The models received the IgakuQA text (Supplementary S1.1 of the paper).

### Notes on the original screen

The original screen presented 30 linked questions without their case history and used a different prompt and scoring procedure for each configuration. Use it only for comparison with Table 1 (Panel B) and Table S7. For the 18 configurations that were later re-evaluated, the file contains the best-scoring prompt within each section. This gives 345 correct answers for Qwen3-235B-A22B-2507, compared with 344 in Table 1. `selected_options` lists the option letters found in the stored prediction. It is empty when none could be read, including the numeric questions. Some predictions of the original screen were stored only in part.

## Versions

- **1.1.0** (December 30, 2026). Adds the analyses that were made after version 1.0.0: Table 2 (pairs of configurations), Tables S16 and S17, Figure S2, `results/reevaluation/missing_image_statements.csv`, and further numbers in `results/analysis.json`. One of these is how often neither answer was correct when the two answers of a pair differed (`pairs_with_different_answers`; Supplementary S6.6). The preprint has a new title, and its tables and figures have a new order. Table 2 of version 1.0.0 is now Table 3. It omits the two rows that grouped questions by the presence of a flagged option, and Supplementary Section S4 reports the flagged-option results. The former Figure 3 is now Figure S1. The scored answers, the scoring rules and the other tables of version 1.0.0 are unchanged.
- **1.0.0** (December 29, 2026). First release, archived at [doi:10.5281/zenodo.25745871](https://doi.org/10.5281/zenodo.25745871). Its title is that of an earlier draft of the preprint.

The DOI [10.5281/zenodo.25745870](https://doi.org/10.5281/zenodo.25745870) always leads to the latest archived version.

## License

Code is released under the MIT License (`LICENSE`). The files in `data/`, `results/`, `tables/` and `figures/` are released under CC BY 4.0 (`LICENSE-DATA`). These licenses do not cover the examination, IgakuQA or the models.
