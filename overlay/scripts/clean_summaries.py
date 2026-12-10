"""Remove '{' / '}' from the LLM summaries. Mixtral occasionally emits LaTeX-style artifacts (e.g. '_{\\_}-year-old');
the official Environment calls str.format() on the whole chat text to fill in '{first_hypothesis}', which raises on
any other brace. 3 / 2,400 summaries (all train) are affected."""
import sys
from pathlib import Path
import pandas as pd
for f in sys.argv[1:]:
    df = pd.read_csv(f)
    bad = df["Patient History Summary"].str.contains(r"[{}]")
    df["Patient History Summary"] = df["Patient History Summary"].str.replace("{", "", regex=False).str.replace("}", "", regex=False)
    df.to_csv(f, index=False)
    print(f"{f}: removed braces from {int(bad.sum())} summaries")
