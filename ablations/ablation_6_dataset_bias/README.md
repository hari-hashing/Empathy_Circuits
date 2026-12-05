# Ablation 6 - Dataset / language bias

**Question.** The paper's own limitation section says the subspace likely encodes "Western empathy" because the data are English
and Western-centric. How much does the extracted subspace change with (a) how the neutral control is built (affect removed vs
unrelated scenario), (b) the language of the prompts (en / es / hi / zh built-in sets), (c) real-text sources
(EmpatheticDialogues vs GoEmotions-neutral)?

**Run.** `python ablations/ablation_6_dataset_bias/run.py --model qwen-32b` (a multilingual model is advisable).

**Outputs.** `results.json`, `overlap.png` (principal-angle overlap), `transfer_auroc.png` (direction of source *i* evaluated on source *j*).

**Caveats.** The es/hi/zh sets are tiny (24 pairs each, 8 events) and hand-written; language is not culture. A claim about
culture-specific empathy needs culturally grounded data (e.g. native-speaker-authored dialogues), which this repo does not ship.
`ed_goemotions` is skipped automatically if the datasets cannot be loaded.
