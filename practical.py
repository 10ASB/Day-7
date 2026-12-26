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

labels = ['Yes','YES','No','No']
print('Raw and normalized entropy',entropy(labels),entropy(list(map(str.lower,labels))))
assert entropy(list(map(str.lower,labels))) == 1
data = load_iris()
a,b,c,d = train_test_split(data.data,data.target,stratify=data.target,random_state=42)
forest = RandomForestClassifier(oob_score=True,random_state=42).fit(a,c)
print('OOB',forest.oob_score_,'test',forest.score(b,d))
result = permutation_importance(forest,b,d,n_repeats=20,random_state=42)
for row in zip(data.feature_names,forest.feature_importances_,result.importances_mean,result.importances_std):
    print(*row)
assert np.isclose(forest.feature_importances_.sum(),1)
