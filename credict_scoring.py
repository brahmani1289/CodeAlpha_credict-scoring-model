import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay

# Load dataset
df = pd.read_csv("german_credit_data.csv")

# Encode categorical columns
object_cols = df.select_dtypes(include=['object','string']).columns
for col in object_cols:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

# Scale numeric columns
scaler = StandardScaler()
numeric_cols = ['month_duration','credit_amount','age']
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

# Split features and target
X = df.drop('target', axis=1)
y = df['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Logistic Regression
log_model = LogisticRegression(max_iter=1000, class_weight='balanced')
log_model.fit(X_train, y_train)
y_pred_log = log_model.predict(X_test)
print("\nLogistic Regression Report:\n", classification_report(y_test, y_pred_log))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_log))

# Random Forest
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)
print("\nRandom Forest Report:\n", classification_report(y_test, y_pred_rf))
print("ROC-AUC:", roc_auc_score(y_test, y_pred_rf))

# Confusion Matrix for Random Forest
cm = confusion_matrix(y_test, y_pred_rf)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=rf_model.classes_)
disp.plot(cmap=plt.cm.Blues)
plt.title("Random Forest Confusion Matrix")
plt.savefig("confusion_matrix.png")   # 🔽 saves as PNG
plt.show()
plt.close()

# ROC Curve for Random Forest
roc_disp = RocCurveDisplay.from_estimator(rf_model, X_test, y_test)
roc_disp.plot()
plt.title("Random Forest ROC Curve")
plt.savefig("roc_curve.png")          # 🔽 saves as PNG
plt.show()
plt.close()

# Feature Importance
importances = rf_model.feature_importances_
indices = np.argsort(importances)[::-1]
print("\nTop 10 Important Features (Random Forest):")
for i in indices[:10]:
    print(f"{X.columns[i]}: {importances[i]:.4f}")
    # Save reports to a text file
with open("model_results.txt", "w") as f:
    f.write("Logistic Regression Report:\n")
    f.write(classification_report(y_test, y_pred_log))
    f.write("\nROC-AUC: " + str(roc_auc_score(y_test, y_pred_log)) + "\n\n")

    f.write("Random Forest Report:\n")
    f.write(classification_report(y_test, y_pred_rf))
    f.write("\nROC-AUC: " + str(roc_auc_score(y_test, y_pred_rf)) + "\n")

    
