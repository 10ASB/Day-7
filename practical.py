"""Install scikit-learn numpy. Compare impurity and test permutation importance."""
from collections import Counter
from math import log2
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

def entropy(labels):
    p = [v/len(labels) for v in Counter(labels).values()]
    return -sum(x*log2(x) for x in p)

def information_gain(labels, branches):
    if len(labels) == 0 or len(labels) != len(branches):
        raise ValueError("Provide one branch per example")
    children = {}
    for label, branch in zip(labels, branches):
        children.setdefault(branch, []).append(label)
    return entropy(labels) - sum(len(child) * entropy(child)
                                 for child in children.values()) / len(labels)


labels = ['Yes','YES','No','No']
print('Raw and normalized entropy',entropy(labels),entropy(list(map(str.lower,labels))))
assert entropy(list(map(str.lower,labels))) == 1
normalized = [label.lower() for label in labels]
assert np.isclose(information_gain(normalized, [0,0,1,1]), 1)
assert np.isclose(information_gain(normalized, [0,1,0,1]), 0)
print("Gain for a 3:1 split", information_gain(normalized, [0,0,0,1]))
data = load_iris()
a,b,c,d = train_test_split(data.data,data.target,stratify=data.target,random_state=42)
# On Iris, compare a numeric threshold split against the unsplit training set.
branches = a[:, 2] <= np.median(a[:, 2])
gain = information_gain(c, branches)
assert 0 <= gain <= entropy(c)
assert np.isclose(information_gain(c, np.zeros(len(c))), 0)
print("Petal length median split gain (bits)", gain)
forest = RandomForestClassifier(oob_score=True,random_state=42).fit(a,c)
# Exclude rows with no out-of-bag votes from uncertainty calculations.
votes = forest.oob_decision_function_
covered = votes.sum(axis=1) > 0
oob_labels = forest.classes_[votes[covered].argmax(axis=1)]
print('OOB coverage', int(covered.sum()), 'of', len(c))
for species, name in enumerate(data.target_names):
    mask = c[covered] == species
    if mask.any():
        print(name, 'OOB recall', (oob_labels[mask] == species).mean(), 'support', mask.sum())
if covered.all():
    np.testing.assert_allclose((oob_labels == c).mean(), forest.oob_score_)
print('OOB',forest.oob_score_,'test',forest.score(b,d))
result = permutation_importance(forest,b,d,n_repeats=20,random_state=42)
for row in zip(data.feature_names,forest.feature_importances_,result.importances_mean,result.importances_std):
    print(*row)
assert np.isclose(forest.feature_importances_.sum(),1)
