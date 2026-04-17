# Import necessary libraries
import random
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import precision_recall_curve, accuracy_score, precision_score, classification_report, confusion_matrix, roc_curve, auc
from imblearn.over_sampling import SMOTE  # Import SMOTE for dataset balancing

# Load dataset
df = pd.read_csv('spam.csv', encoding='latin-1').iloc[:, :2]
df.columns = ['label', 'message']
df['label'] = df['label'].map({'ham': 0, 'spam': 1})

# Display dataset before cleaning
print(df.head()) 

# Label Encoding
df['label'] = LabelEncoder().fit_transform(df['label'])  # 'ham' -> 0, 'spam' -> 1
df['label'].value_counts()

# Show missing values before cleaning
print("\nMissing Values Before Cleaning:\n", df.isnull().sum())

# Handling missing values
df.dropna(inplace=True)

# Display dataset after cleaning
print("\nMissing Values After Cleaning:\n", df.isnull().sum())
np.random.seed(42)
random.seed(42) 
#check for duplicate columns
df.duplicated().sum()

#remove duplicates
df=df.drop_duplicates(keep='first')
df.duplicated().sum()
print(df)

# Check class distribution
print("\nClass Distribution Before Balancing:\n", df['label'].value_counts(normalize=True) * 100)

# Spam vs Ham Pie Chart
plt.figure(figsize=(6, 6))
df['label'].value_counts().plot.pie(autopct='%1.1f%%', labels=['Ham', 'Spam'], colors=['lightblue', 'salmon'])
plt.title('Proportion of Spam vs Ham Messages')
plt.ylabel('')
plt.show()

# Feature Engineering
df['num_characters'] = df['message'].apply(len)
df['num_words'] = df['message'].apply(lambda x: len(x.split()))
df['num_sentences'] = df['message'].apply(lambda x: x.count('.') + x.count('!') + x.count('?'))

# Data Visualization
sns.pairplot(df[['num_characters', 'num_words', 'num_sentences', 'label']], hue='label')
plt.show()

# Heatmap of feature correlation
plt.figure(figsize=(8, 6))
sns.heatmap(df[['num_characters', 'num_words', 'num_sentences']].corr(), annot=True, cmap='coolwarm')
plt.title('Feature Correlation Heatmap')
plt.show()

# Word Clouds
def plot_wordcloud(label, title):
    words = ' '.join(df[df['label'] == label]['message'])
    wc = WordCloud(width=500, height=300, background_color='white').generate(words)
    plt.figure(figsize=(6, 4))
    plt.imshow(wc, interpolation='bilinear')
    plt.axis('off')
    plt.title(title)
    plt.show()

plot_wordcloud(1, "Spam Word Cloud")
plot_wordcloud(0, "Ham Word Cloud")

# Message Length Distribution
plt.figure(figsize=(10, 5))
sns.histplot(df[df['label'] == 0]['num_characters'], color='red', label='Ham', kde=True, bins=50)
sns.histplot(df[df['label'] == 1]['num_characters'], color='blue', label='Spam', kde=True, bins=50)
plt.legend()
plt.title('Message Length Distribution')
plt.show()

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(df['message'], df['label'], test_size=0.2, random_state=42)

# Vectorization
vectorizer = TfidfVectorizer(stop_words='english', max_features=5000)
X_train_tfidf = vectorizer.fit_transform(X_train)
X_test_tfidf = vectorizer.transform(X_test)

# Balancing the dataset using SMOTE
smote = SMOTE(random_state=42)
X_train_resampled, y_train_resampled = smote.fit_resample(X_train_tfidf, y_train)

# Check class distribution after balancing
print("\nClass Distribution After Balancing:\n", pd.Series(y_train_resampled).value_counts(normalize=True) * 100)

# Models
models = {
    "Naïve Bayes": MultinomialNB(),
    "Logistic Regression": LogisticRegression(),
    "SVM": SVC(probability=True),
    "KNN": KNeighborsClassifier(),
    "Random Forest": RandomForestClassifier(),
    "Decision Tree": DecisionTreeClassifier()
}

# Training & Evaluation
results = []
for name, model in models.items():
    model.fit(X_train_resampled, y_train_resampled)  # Train on balanced data
    y_pred = model.predict(X_test_tfidf)  # Test on original test set
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    results.append([name, acc, prec])

# Results DataFrame
results_df = pd.DataFrame(results, columns=['Algorithm', 'Accuracy', 'Precision'])
print(results_df)

# Accuracy & Precision Plot
plt.figure(figsize=(10, 6))
bar_width = 0.4
x = np.arange(len(results_df['Algorithm']))
plt.bar(x - bar_width/2, results_df['Accuracy'], bar_width, label='Accuracy', color='blue')
plt.bar(x + bar_width/2, results_df['Precision'], bar_width, label='Precision', color='orange')
plt.xticks(x, results_df['Algorithm'], rotation=45)
plt.ylabel('Value')
plt.title('Algorithm Accuracy vs Precision')
plt.legend()
plt.show()

# Summary Statistics for Ham Messages
ham_stats = df[df['label'] == 0][['num_characters', 'num_words', 'num_sentences']].describe()
print("Summary Statistics for Ham Messages:\n", ham_stats)

# Summary Statistics for spam Messages
spam_stats = df[df['label'] == 1][['num_characters', 'num_words', 'num_sentences']].describe()
print("Summary Statistics for spam Messages:\n", spam_stats)


# Confusion Matrices
plt.figure(figsize=(12, 6))
for i, (name, model) in enumerate(models.items(), 1):
    y_pred = model.predict(X_test_tfidf)
    cm = confusion_matrix(y_test, y_pred)
    plt.subplot(2, 3, i)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(f'{name} Confusion Matrix')
plt.tight_layout()
plt.show()

from sklearn.model_selection import GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import numpy as np

# Example: features = X, labels = y

models = {
    "SVM": (SVC(), {
        'C': [0.1, 1, 10],
        'kernel': ['linear', 'rbf']
    }),
    "Random Forest": (RandomForestClassifier(), {
        'n_estimators': [50, 100],
        'max_depth': [None, 10, 20]
    }),
    "Logistic Regression": (LogisticRegression(max_iter=1000), {
        'C': [0.01, 0.1, 1, 10]
    }),
    "KNN": (KNeighborsClassifier(), {
        'n_neighbors': [3, 5, 7]
    }),
    "Decision Tree": (DecisionTreeClassifier(), {
        'max_depth': [None, 10, 20],
        'criterion': ['gini', 'entropy']
    }),
    "Naive Bayes": (MultinomialNB(), {
        'alpha': [0.1, 1, 10]
    })
}

# Use balanced training data and actual test set
X_train = X_train_resampled
y_train = y_train_resampled
X_test = X_test_tfidf

results = {}

for name, (model, params) in models.items():
    print(f"\nRunning GridSearchCV for {name}")
    grid = GridSearchCV(model, params, cv=5, scoring='f1')  # or 'precision' / 'recall'
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_
    score = best_model.score(X_test, y_test)
    results[name] = {
        "Best Score": score,
        "Best Params": grid.best_params_,
        "Model": best_model
    }
    print(f"{name} Best Score: {score:.4f}")
    print(f"{name} Best Params: {grid.best_params_}")
    print(classification_report(y_test, best_model.predict(X_test)))
    
# ROC Curve for Best Models after GridSearch
plt.figure(figsize=(10, 6))
for name, result in results.items():
    model = result["Model"]
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_score = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f'{name} (AUC={auc_score:.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve (after GridSearchCV)')
plt.legend()
plt.show()

# Precision-Recall Curve for Best Models after GridSearch
plt.figure(figsize=(10, 6))
for name, result in results.items():
    model = result["Model"]
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]
        precision, recall, _ = precision_recall_curve(y_test, y_proba)
        plt.plot(recall, precision, label=name)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve (after GridSearchCV)')
plt.legend()
plt.show()


# Best Model Selection
best_model_index = results_df['Accuracy'].idxmax()
best_model_name = results_df.loc[best_model_index, 'Algorithm']
best_model_accuracy = results_df.loc[best_model_index, 'Accuracy']
print(f"\nBest Performing Model: {best_model_name} with Accuracy {best_model_accuracy:.4f}")