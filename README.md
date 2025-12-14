# Deep Fake Comsys Hackathon 6 - Team Aurora 🥉

Hey there! 👋 Welcome to the repository for **Team Aurora's** submission for the **Deep Fake Comsys Hackathon 6**. 

We're super excited to share that our team secured the **3rd Position** overall in this hackathon! 🎉 It was a grueling but incredibly fun experience diving deep into audio forensics, battling severe class imbalances, and figuring out how to make models generalize from real to synthetic speech.

Below is a quick rundown of what we built across the three main tasks of the challenge. You can find detailed reports for each task in the PDFs included in this repo (`comsys_A.pdf`, `comsys6_taskb_report.pdf`, and `Comsys6_TaskC.pdf`).

## 🚀 The Work

### Task A: Multi-Class Deepfake Detection
The goal here was to distinguish between real and fake audio, while also disentangling intrinsic spoofing artifacts from extrinsic channel distortions (like background noise or compression). We had four classes: Real, Real-Distorted, Fake, and Fake-Distorted.

**Our Approach:**
- We adapted the **AASIST** architecture (a robust graph attention network) to model both spectral and temporal artifacts.
- Handled severe data imbalance using Weighted Cross-Entropy Loss.
- Implemented a neat **3-stage sequential training pipeline**: 
  1. Base model training.
  2. "Generalist" model training on 100% of the data.
  3. **Hard Negative Mining** loop to specifically fine-tune on edge cases where the model was struggling (mostly the distorted classes).
- The final inference was an ensemble of all three models, which bumped our F1-score to nearly perfect on the test set!

### Task B: Gender & Deepfake Detection
This task upped the ante by asking us to not only detect deepfakes but also identify the gender of the speaker (Female Real, Male Real, Female Fake, Male Fake).

**Our Approach:**
- We utilized a pre-trained **Wav2Vec 2.0** model from Hugging Face as our feature encoder to grab latent speech representations.
- Fine-tuned the transformer backbone to capture long-range temporal dependencies.
- Kept the preprocessing simple (16kHz resampling, fixed 10s padding/truncation) and trained it using a standard Cross-Entropy objective. The pre-trained weights gave us a massive head start here.

### Task C-I: Deepfake Subject Detection (Semi-Supervised)
This was probably the hardest task. We had to predict the *identity* of the subject being impersonated, but we only had **10% labeled training data** (all real speech) and were evaluated purely on deepfakes!

**Our Approach:**
- Backbone: **ECAPA-TDNN** trained with Additive Angular Margin Softmax (AAM-Softmax) to ensure crisp separation between speaker embeddings.
- **Heavy Augmentation:** Since we had a domain shift from real to deepfake, we applied 15 different augmentations (noise, pitch shifts, reverberation, codec degradation) during training, plus Test-Time Augmentation (TTA) during inference.
- **Iterative Self-Training:** We used the 90% unlabeled data by generating pseudo-labels, filtering out low-confidence predictions, and retraining from scratch iteratively to prevent confirmation bias. This bumped our F1 score from ~33% to ~65%!

---
*Feel free to poke around the code and notebooks! We learned a ton building this and hope you find some of the methodologies interesting.*
