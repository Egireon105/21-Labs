import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split # pyright: ignore[reportUnknownVariableType]
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

df = pd.read_csv('robots.csv')
X = df.drop(columns='service')
y = df['service']
X_tmp, X_test, y_tmp, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(
    X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=42)
print('Размеры:', len(X_train), len(X_val), len(X_test))

models = {
    'tree': DecisionTreeClassifier(max_depth=3, random_state=42),
    'forest_10': RandomForestClassifier(n_estimators=10,
        max_depth=2, random_state=42),
    'forest_20': RandomForestClassifier(n_estimators=20,
        max_depth=3, random_state=42),
    'forest_80': RandomForestClassifier(n_estimators=80,
        max_depth=6, random_state=42)}
scores = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    scores[name] = accuracy_score(y_val, model.predict(X_val))
    print(name, round(scores[name], 3))
best = max(scores, key=scores.get) # type: ignore
print('Выбран:', best)
print('Test:', round(accuracy_score(y_test,
    models[best].predict(X_test)), 3))

forest = models['forest_80']
importance = pd.Series(forest.feature_importances_, index=X.columns)
print(importance.sort_values(ascending=False))
print('Сумма:', round(importance.sum(), 3))
importance.sort_values().plot.barh(color='teal')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('importance.png', dpi=140)
plt.close()

overfit = {
    'depth_2': RandomForestClassifier(n_estimators=50, max_depth=2,
                                      random_state=42),
    'depth_None': RandomForestClassifier(n_estimators=50, max_depth=None,
                                          random_state=42),
}
for name, model in overfit.items():
    model.fit(X_train, y_train)
    train_acc = accuracy_score(y_train, model.predict(X_train))
    val_acc = accuracy_score(y_val, model.predict(X_val))
    print(name, '| train:', round(train_acc, 3),
          '| val:', round(val_acc, 3),
          '| разница:', round(train_acc - val_acc, 3))

imp = pd.Series(models['forest_80'].feature_importances_,
                index=X.columns).sort_values(ascending=False)
most_imp = imp.index[0]     # самый важный
least_imp = imp.index[-1]   # наименее важный
print('Самый важный:', most_imp, '| Наименее важный:', least_imp)

X_train_red = X_train.drop(columns=[least_imp])
X_val_red = X_val.drop(columns=[least_imp])

forest_red = RandomForestClassifier(n_estimators=80, max_depth=6,
                                    random_state=42)
forest_red.fit(X_train_red, y_train) # pyright: ignore[reportUnknownArgumentType]
val_red = accuracy_score(y_val, forest_red.predict(X_val_red))
print('val исходный forest_80:', round(scores['forest_80'], 3))
print('val без признака', least_imp, ':', round(val_red, 3))