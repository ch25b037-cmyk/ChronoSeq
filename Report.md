# ChronoSeq Report

## Task 1 - Classification of Intent

### Model - Intent LSTM

- The input sentence was converted to lowercase tokens and then mapped to token IDs using a vocabulary built from the training data.
- Each token ID was passed through an embedding layer.
- A unidirectional vanilla LSTM read the sentence from left to right.
- The final hidden state of the LSTM was used as the sentence representation.
- A linear classification layer converted this final state into one of the four intent labels:
  - `CREATE_EVENT`
  - `SET_REMINDER`
  - `QUERY_FREE_TIME`
  - `CANCEL`
- This solved the intent task because the complete meaning of the sentence can usually be captured after reading the whole sequence.

### Evaluation

- Accuracy is the main metric for this task because each example has exactly one correct intent.
- Class-wise accuracy or a confusion matrix is also useful, because it shows whether the model is confusing similar intents such as creating an event and setting a reminder.

## Task 2 - Slot Filling / Entity Tagging

### Model - Bidirectional LSTM

- The same tokenized input sentence was used.
- Each token was mapped to an embedding.
- A Bidirectional LSTM was used so that every token could be predicted using both left-side and right-side context.
- A linear layer predicted a BIO tag for each token.
- Padding tokens were ignored during training and evaluation.
- The model outputs a space-separated tag string, for example:

```text
O O O B-PERSON O B-TIME
```

- This solved the slot filling task because entities like dates, times, people, and event names depend heavily on surrounding words.

### Evaluation

- Token-level accuracy is useful because the model predicts one tag per token.
- Entity-level precision, recall, and F1 are better for checking whether full slots were found correctly.
- This is important because a high token accuracy can still hide mistakes on rare entity tags, since many tokens are usually `O`.

## Task 3 - Date/Time String Normalization

### Goal

- The aim of Task 3 was to convert the date and time mentioned in the raw sentence into a canonical string.
- The output format was one of:
  - `YYYY-MM-DD`
  - `HH:MM`
  - `YYYY-MM-DD HH:MM`
  - `NA`
- We treated this as a sequence-to-sequence problem, where the input is the sentence and the output is a generated character sequence.

### First Attempt

- In the first attempt, we started by loading the dataset and separating the useful fields:
  - `raw_text`
  - `date_iso`
  - `time_hm`
- We created the target string manually from `date_iso` and `time_hm`.
- If both date and time were present, the target became:

```text
YYYY-MM-DD HH:MM
```

- If only date was present, the target became:

```text
YYYY-MM-DD
```

- If only time was present, the target became:

```text
HH:MM
```

- If neither was present, the target became:

```text
NA
```

- We built an input vocabulary from the sentence tokens and an output vocabulary from the characters used in the target strings.
- The model was planned as an encoder-decoder LSTM:
  - the encoder reads the input sentence,
  - the decoder generates the normalized output string.
- This attempt helped us understand how to prepare the data, how to build the target strings, and how to train using character-level outputs.

### Problems in the First Attempt

- The decoder was made bidirectional, which was not correct for this task.
- In a real generation problem, the decoder should generate one token after another from left to right.
- A bidirectional decoder would depend on future output positions, so it does not match the required plain LSTM encoder-decoder setup.
- The first attempt mainly tracked training and validation loss.
- Loss became very small, but that did not clearly prove that the generated final string was exactly correct.
- For this task, even one wrong character makes the date/time output wrong, so exact-match accuracy is more useful than loss alone.
- Because of these issues, we made a second attempt with a cleaner architecture and better evaluation.

### Second Attempt - Final Model

- In the second attempt, we corrected the model into a proper LSTM encoder-decoder without attention.
- The raw sentence was still used as the input.
- The target string was still built from `date_iso` and `time_hm`.
- The encoder was allowed to be bidirectional because the task brief allows the encoder to be uni- or bidirectional.
- The decoder was changed to a unidirectional LSTM, which matches the requirement.
- Since the encoder was bidirectional, its final forward and backward states were joined together.
- These joined encoder states were passed through linear layers to create the initial hidden and cell states for the decoder.
- During training, the decoder received the correct previous target character using teacher forcing.
- During inference, the decoder started with `<SOS>` and generated one character at a time until it produced `<EOS>`.
- Padding was ignored in the loss so that shorter and longer strings could be trained in the same batch.
- No attention mechanism was used.

### Why the Second Attempt Was Better

- It followed the required architecture more correctly:
  - LSTM encoder,
  - unidirectional LSTM decoder,
  - no attention,
  - decoder initialized from the encoder final state.
- It used exact-match accuracy to check whether the full generated output was correct.
- It also broke accuracy into groups:
  - date and time,
  - date only,
  - time only,
  - no date/time.
- This helped show where the model was strong and where it struggled.
- The model performed best on `no_datetime` examples because those always map to `NA`.
- It performed reasonably on `date_only` and `time_only` examples.
- The hardest group was `date_and_time`, because the model had to generate a longer string with both parts exactly correct.

### Evaluation

- Exact-match accuracy is the most important metric because the generated canonical string must be completely correct.
- Character-level accuracy can help debug partial mistakes, but exact match is stricter and more meaningful for the final pipeline.
- In the second attempt, the final test exact-match accuracy was about `0.717`.
- The test breakdown was:
  - `date_and_time`: `0.513`
  - `date_only`: `0.812`
  - `no_datetime`: `1.000`
  - `time_only`: `0.695`

## Final Pipeline

- The final script loads the three trained models from the `models` folder.
- For a new sentence, it predicts:
  - the intent string,
  - the BIO tag string,
  - the normalized date/time string.
- These three outputs are joined using the required pipe-delimited format:

```text
<INTENT>|<BIO_TAGS>|<CANONICAL_DATETIME_OR_NA>
```

### Example

```text
SET_REMINDER|O O O O B-PERSON O B-TIME|16:00
```

## Dataset Notes

- The dataset already provides separate fields for `intent`, `tags`, `date_iso`, and `time_hm`, so the models were trained using the direct labels rather than trying to learn from the combined target string.
- The `template` column was not used as an input feature, because it would leak information about how the data was generated.
- Padding was only used to batch variable-length sentences and was ignored where needed.
