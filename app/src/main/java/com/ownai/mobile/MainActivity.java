package com.ownai.mobile;

import android.app.Activity;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.text.InputType;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.Window;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.BufferedInputStream;
import java.io.BufferedOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Offline OwnAI application. Training and generation run on the phone. */
public final class MainActivity extends Activity {
    private static final String MODEL_FILE = "ownai-model.owai";
    private static final String STARTER_TEXT =
            "OwnAI is a small language model created from scratch. It begins with random neural network weights. " +
            "It does not contain another AI model, and it does not connect to an online AI service. " +
            "A language model learns statistical patterns from examples of text. During training it reads a sequence " +
            "of characters and learns to predict the next character. A neural network uses adjustable numbers called " +
            "weights. Training changes those weights to reduce prediction error. This process is called optimization. " +
            "OwnAI uses a recurrent neural network, also called an RNN. The hidden state carries information from one " +
            "character to the next. The model uses backpropagation through time to calculate gradients, then Adam to " +
            "update its weights. The model can generate new text by repeatedly predicting and sampling the next character. " +
            "The generated text is based only on the training examples. A small model may repeat phrases, make mistakes, " +
            "or produce text that does not make sense. More training text does not automatically mean better knowledge; " +
            "the examples must be accurate, useful, and allowed to be used. " +
            "A good experiment changes one setting at a time and records the result. Training loss measures how well " +
            "the model predicts characters in the training text. A lower training loss means it fits that text better, " +
            "but it does not prove that the model understands the world. Testing on new text is important. " +
            "A dataset is a collection of examples. A tokenizer converts text into symbols the model can process. " +
            "This first version uses each Unicode character as a token. A future version can add subword tokens, " +
            "a larger architecture, better datasets, evaluation tools, and safer chat behavior. " +
            "In English, hello means a greeting. Thank you is a polite way to show appreciation. " +
            "In Kiswahili, habari is a greeting, asante means thank you, and karibu means welcome. " +
            "Habari yako? Nzuri, asante. Jambo. Karibu. " +
            "Learning requires examples, practice, feedback, and careful testing. " +
            "OwnAI should explain what it has learned and should never pretend that an untrained model is intelligent. " +
            "The goal is to build every part, understand every part, and measure what works. " +
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ abcdefghijklmnopqrstuvwxyz 0123456789 .,!?;:'\\"()-\\n";

    private final Handler mainHandler = new Handler(Looper.getMainLooper());
    private final ExecutorService worker = Executors.newSingleThreadExecutor();
    private volatile RnnLanguageModel model;
    private EditText trainingText;
    private EditText promptText;
    private TextView statusText;
    private TextView lossText;
    private TextView generatedText;
    private ProgressBar progressBar;
    private Button trainButton;
    private Button generateButton;
    private Button loadButton;
    private Button saveButton;
    private boolean training;

    @Override
    public void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        Window window = getWindow();
        window.setStatusBarColor(Color.rgb(12, 17, 26));
        window.setNavigationBarColor(Color.rgb(12, 17, 26));
        window.getDecorView().setSystemUiVisibility(0);
        buildInterface();
    }

    private void buildInterface() {
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.setBackgroundColor(Color.rgb(12, 17, 26));

        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(18), dp(22), dp(18), dp(30));
        scroll.addView(page, new ScrollView.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        TextView brand = text("OWN", 30, Color.WHITE, true);
        brand.setLetterSpacing(0.12f);
        page.addView(brand);
        TextView subtitle = text("AI  /  BUILT FROM ZERO", 12, Color.rgb(115, 210, 180), true);
        subtitle.setPadding(0, dp(2), 0, dp(12));
        page.addView(subtitle);

        TextView explainer = text(
                "A private, offline neural language model. Its weights begin randomly and are trained on the text you provide.",
                14, Color.rgb(202, 211, 224), false);
        explainer.setPadding(0, 0, 0, dp(16));
        page.addView(explainer);

        LinearLayout statusCard = card();
        statusText = text("UNTRAINED  •  no model loaded", 13, Color.rgb(120, 220, 186), true);
        statusCard.addView(statusText);
        lossText = text("Network: character RNN  |  hidden units: 48", 12, Color.rgb(166, 179, 197), false);
        lossText.setPadding(0, dp(7), 0, 0);
        statusCard.addView(lossText);
        page.addView(statusCard, matchWrap());

        addSection(page, "01  /  TRAINING TEXT");
        TextView trainingHint = text(
                "This is the complete teaching material for this first model. Edit it or add your own accurate examples. " +
                "Keep it under 100,000 characters. Only train on text you are allowed to use.",
                12, Color.rgb(166, 179, 197), false);
        trainingHint.setPadding(0, 0, 0, dp(8));
        page.addView(trainingHint);
        trainingText = edit(STARTER_TEXT, 210);
        trainingText.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_MULTI_LINE | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        trainingText.setGravity(Gravity.TOP | Gravity.START);
        page.addView(trainingText, matchWrap());

        trainButton = button("TRAIN FROM RANDOM WEIGHTS", true);
        trainButton.setOnClickListener(v -> startTraining());
        LinearLayout.LayoutParams trainLp = matchWrap();
        trainLp.topMargin = dp(10);
        page.addView(trainButton, trainLp);

        progressBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        progressBar.setMax(100);
        progressBar.setProgress(0);
        LinearLayout.LayoutParams progressLp = matchWrap();
        progressLp.topMargin = dp(10);
        page.addView(progressBar, progressLp);

        addSection(page, "02  /  GENERATE TEXT");
        promptText = edit("OwnAI learns", 54);
        promptText.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_FLAG_CAP_SENTENCES);
        promptText.setSingleLine(true);
        page.addView(promptText, matchWrap());

        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        actions.setPadding(0, dp(10), 0, 0);
        generateButton = button("GENERATE", true);
        generateButton.setOnClickListener(v -> generateText());
        actions.addView(generateButton, new LinearLayout.LayoutParams(0, dp(48), 1f));
        page.addView(actions);

        generatedText = text(
                "Your generated text will appear here after training.",
                15, Color.rgb(224, 231, 240), false);
        generatedText.setPadding(dp(14), dp(14), dp(14), dp(14));
        generatedText.setBackground(roundRect(Color.rgb(23, 31, 45), dp(12)));
        LinearLayout.LayoutParams generatedLp = matchWrap();
        generatedLp.topMargin = dp(10);
        page.addView(generatedText, generatedLp);

        addSection(page, "03  /  MODEL STORAGE");
        TextView storageHint = text(
                "Save stores the learned weights privately on this phone. Load restores those weights. " +
                "The model file is not a pretrained model and is not uploaded anywhere.",
                12, Color.rgb(166, 179, 197), false);
        page.addView(storageHint);
        LinearLayout storageActions = new LinearLayout(this);
        storageActions.setOrientation(LinearLayout.HORIZONTAL);
        storageActions.setPadding(0, dp(10), 0, 0);
        saveButton = button("SAVE MODEL", false);
        saveButton.setOnClickListener(v -> saveModel());
        loadButton = button("LOAD MODEL", false);
        loadButton.setOnClickListener(v -> loadModel());
        storageActions.addView(saveButton, new LinearLayout.LayoutParams(0, dp(46), 1f));
        LinearLayout.LayoutParams loadLp = new LinearLayout.LayoutParams(0, dp(46), 1f);
        loadLp.leftMargin = dp(8);
        storageActions.addView(loadButton, loadLp);
        page.addView(storageActions);

        TextView footer = text(
                "OwnAI v0.2 • Offline • No external model • Experimental character-level RNN",
                11, Color.rgb(111, 128, 151), false);
        footer.setGravity(Gravity.CENTER);
        footer.setPadding(0, dp(24), 0, 0);
        page.addView(footer);

        setContentView(scroll);
    }

    private void startTraining() {
        if (training) return;
        String corpus = trainingText.getText().toString();
        if (corpus.codePointCount(0, corpus.length()) < 80) {
            toast("Add at least 80 characters before training.");
            return;
        }

        training = true;
        setBusy(true);
        progressBar.setProgress(0);
        statusText.setText("TRAINING  •  initializing random weights");
        generatedText.setText("Training is running on this phone. The model starts with random weights.");
        worker.execute(() -> {
            try {
                RnnLanguageModel trained = RnnLanguageModel.trainFromScratch(
                        corpus, 12, 48, System.nanoTime(),
                        (epoch, total, loss) -> mainHandler.post(() -> {
                            progressBar.setProgress((epoch * 100) / total);
                            statusText.setText("TRAINING  •  epoch " + epoch + " of " + total);
                            lossText.setText(String.format(
                                    java.util.Locale.US,
                                    "Training loss: %.4f  |  vocabulary: learning",
                                    loss));
                        })
                );
                model = trained;
                boolean stored = writeModel(trained);
                mainHandler.post(() -> {
                    training = false;
                    setBusy(false);
                    statusText.setText("TRAINED  •  weights created on this phone");
                    lossText.setText(String.format(
                            java.util.Locale.US,
                            "Final training loss: %.4f  |  vocab: %d  |  hidden: %d",
                            trained.getLastTrainingLoss(),
                            trained.getVocabularySize(),
                            trained.getHiddenSize()));
                    generatedText.setText(stored
                            ? "Training complete. The learned model was saved on this phone. Press GENERATE to sample from it."
                            : "Training complete. The model is active in memory, but automatic saving failed. Press SAVE MODEL.");
                    toast("OwnAI training complete.");
                });
            } catch (Exception ex) {
                mainHandler.post(() -> {
                    training = false;
                    setBusy(false);
                    statusText.setText("TRAINING STOPPED");
                    generatedText.setText("Training error: " + ex.getMessage());
                    toast("Training could not finish.");
                });
            }
        });
    }

    private void generateText() {
        RnnLanguageModel current = model;
        if (current == null) {
            toast("Train a model or load a saved model first.");
            return;
        }
        try {
            String answer = current.generate(promptText.getText().toString(), 220, 0.85f,
                    Math.min(12, current.getVocabularySize()));
            generatedText.setText(answer);
        } catch (Exception ex) {
            generatedText.setText(ex.getMessage());
            toast("Generation needs a valid prompt.");
        }
    }

    private void saveModel() {
        RnnLanguageModel current = model;
        if (current == null) {
            toast("There is no trained model to save.");
            return;
        }
        if (writeModel(current)) toast("Model saved privately on this phone.");
        else toast("Could not save the model.");
    }

    private boolean writeModel(RnnLanguageModel current) {
        File target = new File(getFilesDir(), MODEL_FILE);
        File temp = new File(getFilesDir(), MODEL_FILE + ".tmp");
        try (DataOutputStream out = new DataOutputStream(
                new BufferedOutputStream(new FileOutputStream(temp)))) {
            current.writeTo(out);
            out.flush();
        } catch (Exception ex) {
            // A partial temporary file is never treated as a valid model.
            //noinspection ResultOfMethodCallIgnored
            temp.delete();
            return false;
        }
        if (target.exists() && !target.delete()) return false;
        return temp.renameTo(target);
    }

    private void loadModel() {
        if (training) return;
        worker.execute(() -> {
            try {
                File file = new File(getFilesDir(), MODEL_FILE);
                if (!file.isFile()) throw new IllegalStateException("No saved OwnAI model exists yet.");
                RnnLanguageModel loaded;
                try (DataInputStream in = new DataInputStream(
                        new BufferedInputStream(new FileInputStream(file)))) {
                    loaded = RnnLanguageModel.readFrom(in, System.nanoTime());
                }
                model = loaded;
                mainHandler.post(() -> {
                    statusText.setText("LOADED  •  saved weights restored");
                    lossText.setText("Vocabulary: " + loaded.getVocabularySize()
                            + "  |  hidden units: " + loaded.getHiddenSize());
                    toast("Saved OwnAI model loaded.");
                });
            } catch (Exception ex) {
                mainHandler.post(() -> generatedText.setText("Load error: " + ex.getMessage()));
            }
        });
    }

    private void setBusy(boolean busy) {
        trainButton.setEnabled(!busy);
        generateButton.setEnabled(!busy);
        loadButton.setEnabled(!busy);
        saveButton.setEnabled(!busy);
        trainButton.setAlpha(busy ? 0.55f : 1f);
    }

    private void addSection(LinearLayout parent, String label) {
        TextView title = text(label, 12, Color.rgb(115, 210, 180), true);
        title.setPadding(0, dp(22), 0, dp(9));
        parent.addView(title);
    }

    private LinearLayout card() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(14), dp(13), dp(14), dp(13));
        box.setBackground(roundRect(Color.rgb(23, 31, 45), dp(12)));
        return box;
    }

    private EditText edit(String value, int minHeightDp) {
        EditText input = new EditText(this);
        input.setText(value);
        input.setTextColor(Color.rgb(232, 238, 246));
        input.setHintTextColor(Color.rgb(119, 135, 157));
        input.setTextSize(14);
        input.setPadding(dp(13), dp(11), dp(13), dp(11));
        input.setBackground(roundRect(Color.rgb(23, 31, 45), dp(12)));
        input.setMinHeight(dp(minHeightDp));
        input.setGravity(Gravity.TOP | Gravity.START);
        input.setSelection(input.getText().length());
        return input;
    }

    private Button button(String label, boolean primary) {
        Button button = new Button(this);
        button.setText(label);
        button.setTextSize(12);
        button.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        button.setAllCaps(false);
        button.setTextColor(primary ? Color.rgb(8, 25, 25) : Color.rgb(220, 231, 241));
        button.setBackground(roundRect(
                primary ? Color.rgb(115, 210, 180) : Color.rgb(39, 52, 70), dp(12)));
        return button;
    }

    private TextView text(String value, float size, int color, boolean bold) {
        TextView view = new TextView(this);
        view.setText(value);
        view.setTextSize(size);
        view.setTextColor(color);
        if (bold) view.setTypeface(Typeface.DEFAULT, Typeface.BOLD);
        return view;
    }

    private GradientDrawable roundRect(int color, int radius) {
        GradientDrawable drawable = new GradientDrawable();
        drawable.setColor(color);
        drawable.setCornerRadius(radius);
        return drawable;
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
    }

    private int dp(int value) {
        return (int) (value * getResources().getDisplayMetrics().density + 0.5f);
    }

    private void toast(String message) {
        Toast.makeText(this, message, Toast.LENGTH_SHORT).show();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        worker.shutdown();
    }
}
