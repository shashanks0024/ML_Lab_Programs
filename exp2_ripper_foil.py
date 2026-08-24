import pandas as pd
from sklearn.datasets import load_iris
import wittgenstein as lw

# Step 1: Load dataset
iris = load_iris(as_frame=True)
X = iris.data
y = iris.target
df = pd.concat([X, y.rename("target")], axis=1)
print("Dataset head:\n", df.head())

# Step 2: RIPPER Algorithm
model = lw.RIPPER()
model.fit(X, y, pos_class=0)
print("\n=== RIPPER Rules ===")
print(model.ruleset_)

# Step 3: FOIL Implementation
df_bin = df.copy()
df_bin['target'] = (df_bin['target'] == 0).astype(int)
attributes = list(X.columns)

def foil_gain(pos_before, neg_before, pos_after, neg_after):
    if pos_after == 0:
        return -1e9
    return pos_after * ((pos_after / (pos_after + neg_after)) - (pos_before / (pos_before + neg_before)))

def foil(df_input, target_col='target'):
    df_curr = df_input.copy()
    rules = []
    pos_total = df_curr[target_col].sum()
    neg_total = len(df_curr) - pos_total
    
    while pos_total > 0:
        rule = []
        pos_rem, neg_rem = pos_total, neg_total
        covered = df_curr.copy()
        while neg_rem > 0:
            best_gain, best_attr, best_val, best_subset = -1e9, None, None, None
            for attr in attributes:
                for val in df_curr[attr].unique():
                    subset = covered[covered[attr] == val]
                    pos_after = subset[target_col].sum()
                    neg_after = len(subset) - pos_after
                    gain = foil_gain(pos_rem, neg_rem, pos_after, neg_after)
                    if gain > best_gain:
                        best_gain, best_attr, best_val, best_subset = gain, attr, val, subset
            if best_attr is None:
                break
            rule.append((best_attr, best_val))
            covered = best_subset
            pos_rem = covered[target_col].sum()
            neg_rem = len(covered) - pos_rem
        rules.append((rule, 1))
        df_curr = df_curr.drop(covered.index)
        pos_total = df_curr[target_col].sum()
        neg_total = len(df_curr) - pos_total
    return rules

rules = foil(df_bin)
print("\n=== FOIL Learned Rules (Setosa vs Not) ===")
for conds, pred in rules:
    cond_str = " AND ".join([f"{a}={v}" for a, v in conds])
    print(f"IF {cond_str} THEN class={pred}")