# LLM Data Pipeline Lab 1: Preparing WikiText-2 for GPT-2 Training

This is my submission for LLM Data Pipeline Lab 1 from the course repo (Labs/Data_Labs/LLM_Data_Pipeline). The lab prepares text data for training a language model: it loads the WikiText-2 dataset (text from Wikipedia articles), tokenizes it with the GPT-2 tokenizer, cuts the tokens into fixed length blocks and loads them in batches with a PyTorch DataLoader.

When I ran the original notebook I found several problems in the pipeline, so I rewrote the pipeline as a script, pipeline.py, that cleans the data, keeps article boundaries, loses less data, processes both train and validation, checks its own output and saves the result with its stats. The original files (Lab1.ipynb, streaming_shard.py and streaming_shard_gpt2.py) are kept in this repo unchanged.

## Problems I found in the original lab

1. **The dataset does not load anymore.** The notebook loads `load_dataset("wikitext", ...)`, but the dataset was moved on Hugging Face and the short name is no longer accepted. Running the notebook now fails with `HfUriError: Repository id must be 'namespace/name', got 'wikitext'`. The dataset is now at `Salesforce/wikitext`.

![original load error](screenshots/original_load_error.png)

2. **Empty lines are not removed.** The notebook's own sanity check prints `[]`, because the first line of WikiText-2 is empty. In the train split 12,951 of the 36,718 lines are empty, and they all go through the tokenizer for nothing.

![original lines](screenshots/original_lines.png)

3. **No boundaries between articles.** All text is joined together, so one 128 token block can contain the end of one Wikipedia article and the start of a different one with nothing in between. Language models normally use an end of text token to mark this.
4. **Tokens are dropped in every batch.** The grouping step runs with `batch_size=1000`, and every batch of 1000 lines throws away its leftover tokens that do not fill a full block. This happens about 37 times on the train split, and the notebook never reports how much text is lost. The original made 18,667 blocks.

![original blocks](screenshots/original_blocks.png)

5. **Slow way of joining lists.** `sum(examples["input_ids"], [])` copies the whole list again for every item it adds, which gets slow as the batches get bigger.
6. **The attention mask is built but not used.** The DataLoader only returns `input_ids` and `labels`.

![original batch](screenshots/original_batch.png)

7. **Only the train split is processed**, with no validation data.
8. **Nothing is saved.** Every run downloads and processes everything again, and there is no record of the settings or library versions used.
9. **The install line is wrong.** `!pip install transformers, AutoTokenizer, torch` has commas, AutoTokenizer is not a package, and the `datasets` library is missing.

The two streaming scripts also load the dataset with the old `"wikitext"` name, so they have the same loading problem. I left them unchanged and focused on the main pipeline in the notebook.

## What I changed

All my changes are in pipeline.py:

1. **Loads the dataset from its new location**, `Salesforce/wikitext` with the `wikitext-2-raw-v1` config.
2. **Removes empty lines and groups lines into articles.** In WikiText a new article starts with a title line like ` = Valkyria Chronicles III = `, while section titles look like ` = = Gameplay = = `. The `split_into_articles` function uses this to join the lines of each article into one text.
3. **Adds the GPT-2 end of text token after every article**, so the model can see where one article ends and the next starts.
4. **Joins tokens with `itertools.chain`**, which goes through the lists once instead of copying them again and again like `sum`.
5. **Groups a whole split at once** (`batch_size=None`), so only the last partial block of the split is dropped, and the script reports exactly how many tokens were dropped.
6. **Processes both train and validation** splits.
7. **Checks the output.** It confirms every block has exactly block_size tokens and a full attention mask, and decodes the first block back into text so you can see it is real article text.
8. **Includes the attention mask in the DataLoader batches**, next to input_ids and labels.
9. **Saves the processed data and a stats.json file** with the dataset, tokenizer, block size, library versions and the counts for each split. On the next run it loads the saved data instead of processing again. `--rebuild` forces a fresh run.
10. **Block size is an option** (`--block_size`), so different sizes can be compared. Each size is saved in its own folder, for example processed/block128 and processed/block512.

## Project structure

```
mlops-llm-data-pipeline-lab
├── processed/                  created by pipeline.py (not uploaded)
│   ├── block128/
│   │   ├── train/
│   │   ├── validation/
│   │   └── stats.json
│   └── block512/
├── screenshots/                screenshots used in this README
├── Lab1.ipynb                  original, unchanged
├── streaming_shard.py          original, unchanged
├── streaming_shard_gpt2.py     original, unchanged
├── pipeline.py                 new
├── .gitignore
├── README.md
└── requirements.txt
```

## What you need to install

1. **Git**: download from https://git-scm.com and install with the default options.
2. **Python 3.11**: I used Python 3.11.9. Download it from https://www.python.org/downloads/ (look under "All releases" for 3.11.9). On Windows, tick "Add Python to PATH" on the first screen of the installer.
3. **Internet access** for the first run, to download the dataset (about 8 MB) and the GPT-2 tokenizer files (about 3 MB). No model weights are downloaded.

## Setup

1. Clone the repo and go into the folder:

```
git clone https://github.com/bpaduru/mlops-llm-data-pipeline-lab.git
cd mlops-llm-data-pipeline-lab
```

2. Create and activate a virtual environment.

On Windows:

```
py -3.11 -m venv venv
venv\Scripts\activate
```

On Mac or Linux:

```
python3.11 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the start of the terminal line. If Windows PowerShell says running scripts is disabled, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, type Y, and try again.

3. Install the packages:

```
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The main versions I used are datasets 5.2.0, transformers 5.26.0, torch 2.15.0, tokenizers 0.23.3 and huggingface_hub 2.6.0. PyTorch is the biggest download, so this can take a few minutes.

## How to run

From the main folder with the venv active:

```
python pipeline.py
```

Run it a second time to see it load the saved data:

```
python pipeline.py
```

Try a different block size:

```
python pipeline.py --block_size 512
```

To process again from scratch, add `--rebuild`.

## What a successful run looks like

On the first run you will see some warnings that are safe to ignore:

1. `You are sending unauthenticated requests to the HF Hub`: the dataset is public, so no Hugging Face login is needed.
2. A warning about symlinks on Windows: the download cache just uses a bit more disk space.
3. `Token indices sequence length is longer than the specified maximum sequence length for this model (4468 > 1024)`: whole articles are longer than GPT-2's limit of 1024 tokens, but they are cut into blocks afterwards, so this does not matter.

Then the script prints `saved processed data and stats to processed\block128` and the stats for both splits:

```
[train]
  raw lines: 36718, empty lines removed: 12951
  articles: 629, tokens: 2392513
  blocks of 128: 18691, dropped tokens: 65
  all blocks full length: True

[validation]
  raw lines: 3760, empty lines removed: 1299
  articles: 60, tokens: 247349
  blocks of 128: 1932, dropped tokens: 53
  all blocks full length: True
```

![pipeline stats 128](screenshots/pipeline_stats_128.png)

The first block decoded back into text, and one batch from the DataLoader:

```
first 40 tokens of the first block, decoded:
' = Valkyria Chronicles III = \n Senjō no Valkyria 3 : Unrecorded Chronicles ( Japanese : 戦場のヴァルキュリア3 , lit'

one batch from the DataLoader:
  input_ids: (8, 128)
  attention_mask: (8, 128)
  labels: (8, 128)
```

![decoded block and batch](screenshots/pipeline_decoded_batch.png)

On the second run it prints `loading saved data from processed\block128`, skips the downloading and processing, and shows the same numbers:

![cached run](screenshots/pipeline_cached.png)

With `--block_size 512`, the token counts stay the same and there are about 4 times fewer blocks:

```
[train]
  blocks of 512: 4672, dropped tokens: 449
  all blocks full length: True

[validation]
  blocks of 512: 483, dropped tokens: 53
  all blocks full length: True
```

and the batch shapes become (8, 512).

![block size 512](screenshots/pipeline_block512.png)

The saved processed/block128/stats.json:

![stats json](screenshots/stats_json.png)

## Before and after

| | Original notebook | My pipeline |
|---|---|---|
| Loads the dataset | No, fails with HfUriError | Yes, from Salesforce/wikitext |
| Empty lines | 12,951 left in | Removed |
| Article boundaries | None | End of text token after each of the 629 articles |
| Train blocks of 128 | 18,667 | 18,691 |
| Tokens dropped | Leftovers dropped in every batch of 1000 lines, never reported | 65 in total on train, reported |
| Splits | Train only | Train and validation |
| Batch contents | input_ids, labels | input_ids, attention_mask, labels |
| Output checked | Sanity check printed `[]` | All blocks checked, first block decoded to real text |
| Saved for reuse | No | Processed data and stats.json saved, loaded on the next run |

## Results and observations

1. **About a third of the raw lines were empty.** 12,951 of the 36,718 train lines (35%) and 1,299 of the 3,760 validation lines were empty.
2. **Less data was lost.** My pipeline made 24 more training blocks than the original (18,691 against 18,667), which is 3,072 more tokens. 629 of those are the new end of text tokens, and the rest is mostly text that the original threw away in its leftovers from each batch.
3. **Only one partial block is dropped per split.** With block size 128 that was 65 tokens on train and 53 on validation, out of almost 2.4 million train tokens.
4. **Block size trades number of examples for length.** Going from 128 to 512 tokens cut the train blocks from 18,691 to 4,672. The dropped tokens on train went up from 65 to 449, because a longer block leaves a bigger leftover at the end, but it is still a tiny part of the data.
5. **Saving the processed data made reruns fast**, because the second run did not need to download, tokenize or group anything.

## What I learned

The data pipeline decides what a language model actually sees, so small details matter. Empty lines, missing article boundaries and leftover tokens are easy to miss when the code runs without errors, and the original notebook's sanity check even printed an empty list without anyone noticing. Printing stats, checking every block and decoding a block back into text made it easy to trust the output. I also learned that pipelines depend on outside services: the dataset moving to a new name on Hugging Face was enough to break the original lab completely.

## Files in this repo

Lab1.ipynb, streaming_shard.py and streaming_shard_gpt2.py are the original lab files, unchanged.
pipeline.py is my improved data pipeline.
screenshots/ has the screenshots used in this README.
requirements.txt has the package versions I used.
The processed folder is created when you run pipeline.py and is not uploaded.
