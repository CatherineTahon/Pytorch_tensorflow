import tensorflow as tf
import keras
from keras import layers, callbacks
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import pandas as pd 
import numpy as np
import time
import os
# python -m tensorboard.main --logdir="C:\Users\Cathe\Pytorch_tensorflow\my_logs"

root_logdir = r"C:\Users\Cathe\Pytorch_tensorflow\my_logs"

run_logdir = os.path.join(
    root_logdir,
    time.strftime("run_%Y_%m_%d-%H_%M_%S")
)

tensorboard_cb = callbacks.TensorBoard(
    log_dir=run_logdir
)

df = pd.read_csv(r"C:\AI_Project_cats\aac_shelter_cat_outcome_eng_NaN.csv")
df = df.dropna(subset=["breed"]).copy()

# Breeds that are rare combined in "other"
top = df["breed"].value_counts().nlargest(10).index
df["target_breed"] = df["breed"].where(df["breed"].isin(top), "Other")

le = LabelEncoder()
y = le.fit_transform(df["target_breed"])
num_classes = len(le.classes_)

# When a cat has a name it becomes 1 otherwise it becomes 0
df['has_name'] = df['name'].apply(lambda x: 0 if pd.isna(x) or str(x) == '*' else 1)
print(df.shape)
print(df.info())
print(df.head())

numerical_cols = ['outcome_age_(years)', 'outcome_year', 'has_name']
cat_cols = ['sex','Spay/Neuter','outcome_type', 'color', 'Cat/Kitten (outcome)']

X_raw = df[cat_cols + numerical_cols]

X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y
)

X_train, X_valid, y_train, y_valid = train_test_split(
    X_train_full, y_train_full, test_size=0.2, random_state=42, stratify=y_train_full
)

X_train = X_train.copy()
X_valid = X_valid.copy()
X_test = X_test.copy()

train_medians = X_train[numerical_cols].median()

# If NaN exist in categorical group we fill it with "Unknown"
for split in (X_train, X_valid, X_test):
    split[cat_cols] = split[cat_cols].fillna("Unknown")
    # If NaN exist in numerical group we fill it with the median
    split[numerical_cols] = split[numerical_cols].fillna(train_medians)

# One hot encoding
X_train = pd.get_dummies(X_train, columns=cat_cols, dtype=int)
X_valid = pd.get_dummies(X_valid, columns=cat_cols, dtype=int).reindex(columns=X_train.columns, fill_value=0)
X_test = pd.get_dummies(X_test, columns=cat_cols, dtype=int).reindex(columns=X_train.columns, fill_value=0)

# We add a scaler because for example age (big range) and name (small range) are not the same
scaler = StandardScaler().fit(X_train)
X_train = scaler.transform(X_train).astype("float32")
X_test = scaler.transform(X_test).astype("float32")
X_valid = scaler.transform(X_valid).astype("float32")

# Save the scaler
joblib.dump(scaler, "scaler.pkl")

print("Baseline (most common classes):",
      round(np.bincount(y_test).max() / len(y_test), 3))

class CustomModel(keras.Model):
    def train_step(self, data):
        # Unpack the data. Its structure depends on your model and
        # on what you pass to `fit()`.
        X, y = data

        with tf.GradientTape() as tape: # Keeps track of the calculation
            y_pred = self(X, training=True)  # Forward pass
            # Compute the loss value
            # (the loss function is configured in `compile()`)
            loss = self.compute_loss(y=y, y_pred=y_pred) 

        # Compute gradients
        trainable_vars = self.trainable_variables
        gradients = tape.gradient(loss, trainable_vars) 
        gradients, _ = tf.clip_by_global_norm(gradients, 5.0) # Gradient clipping

        # Update weights
        self.optimizer.apply(gradients, trainable_vars)

        # Update metrics (includes the metric that tracks the loss)
        for metric in self.metrics:
            if metric.name == "loss":
                metric.update_state(loss) 
            else:
                metric.update_state(y, y_pred)

        # Return a dict mapping metric names to current value
        return {m.name: m.result() for m in self.metrics}
    
    def test_step(self, data):                               # validation
        x, y = data
        y_pred = self(x, training=False)                     # dropout off
        loss = self.compute_loss(y=y, y_pred=y_pred)
        for metric in self.metrics:
            if metric.name == "loss":
                metric.update_state(loss)
            else:
                metric.update_state(y, y_pred)
        return {m.name: m.result() for m in self.metrics}
    
# Construct and compile an instance of CustomModel
inputs = keras.Input(shape=(X_train.shape[1],))

# first run 
# h = layers.Dense(64, activation="relu")(inputs)
# h = layers.Dropout(0.3)(h)
# h = layers.Dense(32, activation="relu")(h)
# outputs = layers.Dense(num_classes)(h)   

# second run
h = layers.Dense(128, activation="relu")(inputs) # bigger because we have a lot of features to learn
h = layers.BatchNormalization()(h) # normalization for better performance
h = layers.Dropout(0.3)(h) # to avoid overfitting
h = layers.Dense(64, activation="relu")(h)
h = layers.BatchNormalization()(h)
h = layers.Dropout(0.2)(h)
outputs = layers.Dense(num_classes)(h)

model = CustomModel(inputs, outputs)
model.compile(optimizer=keras.optimizers.Adam(1e-3),
              loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
              metrics=["accuracy"])

history = model.fit(X_train, y_train,
                    validation_data=(X_valid, y_valid),
                    epochs=20, batch_size=64, callbacks=[tensorboard_cb],)

test_loss, test_acc = model.evaluate(X_test, y_test)
print("Test accuracy:", test_acc)