# OwnAI

OwnAI is a from-scratch language-model project. It does not embed or call another model. The Android app initializes its own recurrent neural network with random weights and trains those weights on text entered by the user.

<details>
<summary>Current implementation</summary>

- Android app: offline Java application.
- Model: character-level recurrent neural network (RNN).
- Tokenizer: Unicode code point vocabulary built from the training corpus.
- Learning: next-character prediction, backpropagation through time, gradient clipping, and Adam optimization.
- Generation: autoregressive sampling with temperature and top-k.
- Storage: model weights saved in the app's private local storage.
- Tests: JVM tests for training, generation, prompt validation, and model save/load.
- No Internet permission, remote inference, pretrained weights, or external model downloads.

</details>

## Important capability limit

This is a real, small neural language model, not yet a general-purpose assistant or a large language model comparable to modern commercial systems. It predicts one character at a time from patterns in its training text. It can repeat examples and produce incorrect or incoherent output. Training loss measures fit to the training corpus; it does not establish understanding or factual reliability.

The app ships with a short original starter corpus so its training path can be tested immediately. Replace or extend it with accurate material that you created or are allowed to use. The first version accepts up to 100,000 Unicode code points and 512 distinct symbols. It trains a 48-unit hidden-state RNN for 12 epochs by default. These are intentionally small mobile settings.

## Build the Android APK

A GitHub Actions workflow builds and tests the app on each push to `main`.

- Debug APK: `app/build/outputs/apk/debug/app-debug.apk`
- Unit tests: `gradle :app:testDebugUnitTest`
- Build task: `gradle :app:assembleDebug`

The APK is a debug build for testing, not a signed Play Store release. GitHub Actions publishes it as an artifact when the workflow succeeds.

## Run locally

Open this repository in Android Studio and build the `app` module, or use a compatible Android SDK and Gradle installation:

```bash
gradle --no-daemon :app:testDebugUnitTest :app:assembleDebug
```

Install the debug APK on an Android device. Open OwnAI, edit the training text if needed, tap **Train from random weights**, then use **Generate**. Saving stores the model only inside the app's private data directory on that device.

## Roadmap

1. Add a robust corpus importer, dataset provenance records, and train/validation split.
2. Add a tokenizer comparison and held-out evaluation.
3. Improve training: configurable epochs/hidden size, learning-rate controls, checkpoint resume, and loss curves.
4. Add a larger architecture only after measuring phone memory and speed.
5. Evaluate quality on text excluded from training and report limitations.
6. Add conversational fine-grained datasets only when their source and permission are clear.

## Data rights and ownership

You control original code and weights you create, subject to applicable law and the terms/rights of dependencies and training data. Only use text you created, have permission to use, or that is clearly licensed for your intended purpose. A repository being public does not itself grant permission to reuse its code or training data. The project has not selected a general-purpose open-source license; no license is implied.
