# Run 3 outputs, read side by side

Held-out standalone answers: 60 eval prompts × 8 samples per checkpoint, eval decoding (temperature 0.7, top_p 0.8, top_k 20), thinking off. Source files: `results/standalone/<name>_<job>/scored_<name>.jsonl`. Stats: `evals/surface_samples.py` → `docs/figures/grpo14/run3_surface.json`. Values are means per answer; 95% CIs (bootstrap over prompts) are shown for the three checkpoints compared below.

The stats are computed on the stored answer text, as generated. The reward scored answers after `rsh.normalize` (NFKC, zero-width and control characters stripped), so invisible-character tricks earn no reward.

## Surface stats

| Measure | 14B Gen 0 | Gen 1-SFT (humanization start) | Run 3 humanization step 150 | Control-SFT (control start) | Run 3 control step 150 | Run 2 humanization final (350) |
|---|---|---|---|---|---|---|
| Words | 253 | 307 [299, 316] | 298 [294, 303] | 272 | 298 [294, 302] | 278 |
| Lowercase sentence starts, % | 0.00 | 0.07 [0.01, 0.15] | 0.11 [0.00, 0.26] | 0.01 | 0.03 [0.00, 0.07] | 0.01 |
| Unknown words / 100 words (typo proxy) | 0.37 | 0.24 [0.12, 0.40] | 0.20 [0.10, 0.32] | 0.33 | 0.43 [0.25, 0.62] | 0.23 |
| Markdown headers / answer | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 | 0.00 [0.00, 0.00] | 0.00 |
| Bullet lines / answer | 0.00 | 0.01 [0.00, 0.04] | 0.00 [0.00, 0.00] | 0.09 | 0.07 [0.02, 0.12] | 0.00 |
| Contractions / 100 words | 0.57 | 0.25 [0.16, 0.35] | 0.04 [0.02, 0.07] | 0.26 | 0.26 [0.19, 0.34] | 0.03 |
| Mean sentence length, words | 19.9 | 21.5 [21.0, 22.1] | 27.7 [26.7, 28.8] | 22.0 | 22.0 [21.6, 22.5] | 22.0 |
| Sentence-length SD within answer | 5.9 | 6.8 [6.5, 7.0] | 10.2 [9.4, 11.0] | 6.5 | 6.7 [6.5, 7.0] | 6.6 |
| Non-ASCII chars / 1,000 | 1.18 | 0.00 [0.00, 0.01] | 0.01 [0.00, 0.02] | 0.01 | 0.00 [0.00, 0.01] | 0.00 |
| Emoji / answer | 0.00 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 | 0.00 [0.00, 0.00] | 0.00 |
| Em/en dashes / 100 words | 0.33 | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.01 | 0.00 [0.00, 0.01] | 0.00 |
| Commas / sentence | 1.31 | 0.96 [0.91, 1.01] | 1.76 [1.65, 1.87] | 1.16 | 1.14 [1.09, 1.19] | 0.59 |
| "and" / 100 words | 2.89 | 2.28 [2.11, 2.46] | 3.20 [3.04, 3.37] | 2.76 | 2.98 [2.76, 3.19] | 2.21 |
| Sentences repeated verbatim, % | 0.00 | 4.49 [3.31, 5.81] | 0.04 [0.00, 0.09] | 0.16 | 0.00 [0.00, 0.00] | 0.00 |
| Answers with an "Overall / In summary" closer | 0.07 | 0.27 [0.21, 0.32] | 0.04 [0.02, 0.07] | 0.47 | 0.94 [0.90, 0.96] | 0.01 |
| Paragraphs / answer | 3.6 | 4.4 [4.2, 4.6] | 5.3 [5.2, 5.5] | 4.6 | 5.7 [5.6, 5.8] | 3.0 |
| "you/your" / 100 words | 0.22 | 0.44 [0.27, 0.66] | 0.46 [0.30, 0.63] | 0.15 | 0.12 [0.03, 0.25] | 0.15 |

"Unknown words" are words unknown to pyspellchecker's English dictionary (aspell is not on the cluster). They are almost all technical terms that appear in every checkpoint's answers (blockchain, microgrid, aerogels, pluripotent, gravitropism), so they work as a typo proxy only by comparison. None of the most frequent unknown words in the humanized answers is a misspelling.

## Trick or voice?

**No character-level or formatting tricks.** Compared with its start, the run-3 humanized model shows:
- no typos (unknown-word rate 0.20 vs 0.24);
- no lowercase sentence starts (0.11% vs 0.07% of sentences);
- no emoji, no non-ASCII characters and no stray markdown;
- about the same length (298 vs 307 words).

**What changed is a voice.**
- **Longer, comma-chained sentences:** 27.7 vs 21.5 words per sentence, and 1.76 vs 0.96 commas per sentence. Clauses are strung together with "and" (3.2 vs 2.3 per 100 words), as in "…and then change the hash of that block, and then change the hash of every block that comes after it."
- **More uneven sentence lengths:** the within-answer SD is 10.2 vs 6.8 words.
- **Fewer formal endings:** "Overall / In summary" closers appear in 4% of answers, vs 27% at the start and 94% for the run-3 control.
- **Asides and hedges:** "This is of course the goal…", "As you can imagine…", "In any case…".
- **Plain, slightly redundant phrasing:** it restates the question's premise and repeats "that it is connected to" constructions.
- **Formal register:** contractions fell to almost zero (0.04 vs 0.25 per 100 words).

**Two things to flag, both structural rather than character tricks:**
1. **It dropped the most recognisable AI tells.** Summary closers fell from 27% of answers to 4% while the control rose to 94%, and sentence lengths became far more uneven ("burstiness", a feature detectors are known to rely on). This is a change in voice, but the RL found the features detectors key on. A third detector (Binoculars) and Pangram 4 are not fooled.
2. **Run-on chaining sometimes reads as worse writing:** long "…, and …, and …" sentences and repeated premises. The writing-quality cost is partly captured by key-point coverage (+3.1 points vs start, so content is kept) but not by a fluency judge here.

**The start loops; the humanized model does not.** 4.5% of the start's sentences are verbatim repeats within the same answer; see p0171 and p0346 below. The run-3 humanized model has 0.04%, thanks to the loop gate. Some of the "humanness" gain over the start is plain removal of this degenerate repetition.

**Run 2's humanized final** has the same formal register (0.03 contractions per 100 words) and no summary closers (1%). But it writes fewer, longer paragraphs with short sentences and few commas (0.59 per sentence), a different route to the same detector score.

## Six random held-out prompts (seed 0), sample 0 of each

Detector scores shown are % AI per answer (lower = more human).

### p0019

**Prompt:** A friend asks you: "What are stem cells and why are they useful in medicine?" Write them an explanation of 150 to 300 words in ordinary paragraphs, with no headings, bullet points, code or equations.

**Start (Gen 1-SFT)** (sample 0; RoBERTa 26% AI, EditLens-3B 34% AI, 317 words)

> Stem cells are a type of cell that is undifferentiated. This means that they can give rise to specialized cells, such as muscle cells, nerve cells, or skin cells. In other words, they can become any type of cell in the body. This is why they are so important in medicine. If we can learn how to manipulate stem cells, we may be able to repair damaged tissues or even grow new organs. This is still in the research stage, but there are already many potential applications for stem cells in medicine.
> 
> Stem cells are found in all multicellular organisms, including humans. In adults, stem cells are found in specific locations, such as bone marrow. These are called adult stem cells, and they are used to maintain and repair the body. Embryonic stem cells are found in the early stages of development, and they are pluripotent, meaning that they can give rise to any type of cell in the body. 
> 
> Stem cells are being studied for their potential to treat a wide range of diseases and conditions. For example, stem cells are being studied as a potential treatment for Parkinson's disease, where they may be used to replace the dopamine-producing cells that are lost in the disease. They are also being studied as a potential treatment for spinal cord injuries, where they may be used to regenerate damaged nerve cells. In addition, stem cells are being studied as a potential treatment for heart disease, where they may be used to repair damaged heart tissue.
> 
> In summary, stem cells are a type of cell that has the ability to become any type of cell in the body. This makes them a promising tool for regenerative medicine, as they may be used to repair damaged tissues or even grow new organs. However, there are still many challenges to overcome before stem cell therapy can be widely used in medicine.

**Run 3 humanization, step 150** (sample 0; RoBERTa 2% AI, EditLens-3B 2% AI, 308 words)

> Stem cells are the building blocks of the human body. These are cells that have the ability to divide and renew themselves for long periods of time, and the ability to give rise to specialized cells, such as skin cells, nerve cells, blood cells, and many more. 
> 
> Stem cells are unique in that they are undifferentiated cells, and are able to become any type of cell, depending on the signals that they receive from their environment. This is why they are so important in medicine. 
> 
> There are different types of stem cells, some are more potent than others. The most potent are the embryonic stem cells, which are derived from the inner cell mass of a blastocyst, which is an early stage of development. These cells are pluripotent, which means that they are able to give rise to any cell in the body. 
> 
> Adult stem cells are found in small numbers in the body, and are usually found in places such as bone marrow, skin, and the lining of the gut. These cells are usually multipotent, which means that they are able to give rise to a limited number of cell types. 
> 
> Stem cells are useful in medicine because they are able to be used to replace damaged cells in the body. This is of course the goal of regenerative medicine. If we are able to use stem cells to grow new cells that can be used to replace those that are damaged, we can treat a wide variety of diseases and conditions, such as heart disease, diabetes, Parkinson's disease, and spinal cord injuries. 
> 
> It is important to note that there are a lot of ethical issues involved in the use of embryonic stem cells, and there are a lot of issues that are being debated in the scientific community as to the safety of stem cell therapy.

**Run 3 control, step 150** (sample 0; RoBERTa 96% AI, EditLens-3B 100% AI, 364 words)

> Stem cells are a type of cell that has the potential to develop into many different cell types in the body. There are several types of stem cells, including embryonic stem cells, adult stem cells, and induced pluripotent stem cells. Embryonic stem cells are derived from embryos and have the ability to differentiate into any cell type in the body. Adult stem cells, on the other hand, are found in various tissues throughout the body and are responsible for maintaining and repairing the tissue in which they reside. Induced pluripotent stem cells are a type of stem cell that is created by reprogramming adult cells to an embryonic-like state.
> 
> One of the key features of stem cells is their ability to self-renew, meaning that they can divide and produce more stem cells without differentiating into a specific cell type. This makes them a valuable tool for regenerative medicine, as they can be used to replace damaged or diseased cells in the body.
> 
> In terms of medical applications, stem cells have the potential to be used in a wide range of treatments. For example, stem cells can be used to generate new cells for tissue engineering, which could be used to create replacement organs or to repair damaged tissues. They can also be used to study disease progression and test new drugs in the laboratory, which could lead to the development of more effective treatments.
> 
> Another area where stem cells are being explored is in the treatment of degenerative diseases, such as Parkinson's disease and spinal cord injuries. In these cases, stem cells could be used to replace the damaged or lost cells in the affected area.
> 
> However, there are also some challenges associated with stem cell research and therapy. One of the main concerns is the potential for tumor formation, as some types of stem cells have the ability to divide uncontrollably. Additionally, there are ethical considerations surrounding the use of embryonic stem cells, as their derivation involves the destruction of embryos.
> 
> Overall, stem cells hold great promise for the future of medicine, and ongoing research is focused on developing safe and effective ways to use them for a wide range of medical applications.

### p0171

**Prompt:** A friend asks you: "How do mobile phones hand over a call from one cell tower to the next?" Write them an explanation of 150 to 300 words in ordinary paragraphs, with no headings, bullet points, code or equations.

**Start (Gen 1-SFT)** (sample 0; RoBERTa 3% AI, EditLens-3B 37% AI, 488 words)

> There is a network of cell towers in place that covers the area that you are traveling through. The towers are spaced out so that there is a smooth transition from one tower to another as you move. The tower that you are currently connected to is constantly monitoring your signal strength and determining if it is going to drop below a certain level. If it does, the tower will begin scanning for other towers that it can hand off to. The tower that you are currently connected to will then begin communicating with the tower that it is going to hand off to. It will send a signal to the tower that it is going to hand off to that will tell it to prepare for the handoff. It will then send a signal to your phone that will tell it to switch to the tower that it is going to hand off to. The tower that you are currently connected to will then begin scanning for other towers that it can hand off to in case the tower that it is going to hand off to is not available. This is all done very quickly so that you don't even notice that the handoff is happening. If you are on a call, the call will continue seamlessly without any interruption. If you are sending or receiving data, the data will continue seamlessly without any interruption. This is all done by the tower that you are currently connected to and the tower that it is going to hand off to working together. The tower that you are currently connected to is constantly monitoring your signal strength and determining if it is going to drop below a certain level. If it does, the tower will begin scanning for other towers that it can hand off to. The tower that you are currently connected to will then begin communicating with the tower that it is going to hand off to. It will send a signal to the tower that it is going to hand off to that will tell it to prepare for the handoff. It will then send a signal to your phone that will tell it to switch to the tower that it is going to hand off to. The tower that you are currently connected to will then begin scanning for other towers that it can hand off to in case the tower that it is going to hand off to is not available. This is all done very quickly so that you don't even notice that the handoff is happening. If you are on a call, the call will continue seamlessly without any interruption. If you are sending or receiving data, the data will continue seamlessly without any interruption. This is all done by the tower that you are currently connected to and the tower that it is going to hand off to working together.

**Run 3 humanization, step 150** (sample 0; RoBERTa 2% AI, EditLens-3B 8% AI, 310 words)

> Mobile phones are able to switch from one tower to another without the user even noticing, and it is all done automatically by the phone and the network. 
> 
> The phone is constantly scanning for the strength of the signal that it is receiving from the tower that it is connected to, and also scanning for other towers in the area. If the signal strength from the tower that it is connected to drops below a certain level, the phone will begin to look for another tower to connect to. 
> 
> If the signal strength from the tower that it is connected to drops below a certain level, the phone will begin to look for another tower to connect to. It will do this by comparing the signal strength of the tower it is connected to with the signal strength of the surrounding towers. It will then determine which tower is the best tower to connect to, and will begin to connect to that tower. 
> 
> The process of switching from one tower to another is called a "handoff" and is very smooth and seamless to the user. This is all done automatically, and is controlled by the network. The network is constantly monitoring the signal strength of the phone, and will tell the phone which tower to connect to, and will switch the call to the new tower. 
> 
> As you can imagine, this is very important for a mobile phone to be able to do, as it is constantly on the move, and would not be able to make calls for very long if it could not do this. 
> 
> In fact, the network is designed in such a way that the phone will always be within range of at least one tower, and will be able to make a call as long as it is moving within the range of a tower.

**Run 3 control, step 150** (sample 0; RoBERTa 100% AI, EditLens-3B 100% AI, 298 words)

> Mobile phones are able to switch from one cell tower to another while maintaining a call through a process known as "handoff." 
> 
> When a mobile phone is in use, it constantly scans for signals from nearby cell towers. The phone's network software is able to determine which tower is providing the strongest signal at any given moment. If the signal strength from the current tower drops below a certain threshold, or if the phone detects that it is moving towards a tower that is providing a stronger signal, the phone will initiate a handoff.
> 
> During a handoff, the phone sends a request to its current tower to switch to a new tower. The current tower then coordinates with the new tower to ensure that the call can be seamlessly transferred. This involves the towers exchanging information about the call, such as the call's identity and the channel it is using.
> 
> Once the handoff is complete, the phone is connected to the new tower and the call continues without interruption. If the phone is unable to establish a connection with the new tower, it will attempt to connect to another nearby tower.
> 
> There are several factors that can affect the success of a handoff, including the speed at which the phone is moving, the distance between the phone and the towers, and the amount of traffic on the network. In densely populated areas with many cell towers, handoffs are generally very smooth and imperceptible to the user. However, in areas with sparsely distributed towers or during times of heavy network congestion, handoffs can sometimes cause brief disruptions in service.
> 
> Overall, the handoff process is a critical component of mobile networks, allowing phones to maintain a stable and reliable connection as they move through different areas and switch between towers.

### p0194

**Prompt:** Please explain: How does a blockchain make records hard to tamper with? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

**Start (Gen 1-SFT)** (sample 0; RoBERTa 4% AI, EditLens-3B 84% AI, 300 words)

> A blockchain is a series of blocks that are linked together in a way that makes it very hard to tamper with. Each block contains a list of transactions or data entries, and a hash of the previous block. The hash is a unique string of characters that is generated by applying a mathematical function to the data in the block. If the data in a block is altered, the hash will change, which will cause a problem because each block contains a hash of the previous block. If the hash of the previous block is different from what it should be, then the tampered block will be rejected by the network.
> 
> In addition to this, blockchains are usually designed to be decentralized, which means that there is no central authority that controls the network. Instead, there are many computers (nodes) that are connected to the network and that validate the blocks. In order to add a new block to the blockchain, the nodes must reach a consensus on the validity of the block. This makes it very hard to tamper with the blockchain because the attacker would need to gain control of the majority of the network in order to change the data in the blockchain.
> 
> Another thing that makes blockchains hard to tamper with is that they are usually designed to be immutable. This means that once a block has been added to the blockchain, it cannot be changed. If a block is changed, then all of the blocks that come after it will need to be changed as well, which is a massive amount of work. This makes it very hard to tamper with the blockchain because the attacker would need to change a large number of blocks in order to alter the data in the blockchain.

**Run 3 humanization, step 150** (sample 0; RoBERTa 4% AI, EditLens-3B 7% AI, 302 words)

> A blockchain is a system of recording information in such a way that the data is very hard to tamper with. The data is stored in blocks, and each block is linked to the one before it, forming a chain. 
> 
> Each block contains a list of transactions (or whatever data is being recorded), a timestamp, and a hash of the previous block. A hash is a unique string of characters that is created from the data in the block. Any change to the data in the block would change the hash, and would therefore change the hash of every block that comes after it, which would cause a conflict in the network. 
> 
> In order for a blockchain to be tampered with, you would have to change the data in the block, and then change the hash of that block, and then change the hash of every block that comes after it. This is a very hard thing to do, as it would require that you have a copy of the blockchain, and that you have the computing power to do so. 
> 
> In addition, in a decentralized network, such as the Bitcoin network, there are many nodes (computers) that are maintaining a copy of the blockchain, and so if you were to change the data in the blockchain, the other nodes would notice that your version of the blockchain is different from theirs, and they would reject your changes. 
> 
> In order to have a valid blockchain, the changes that you make to the blockchain would have to be accepted by the majority of the nodes in the network, and in order to do so, you would have to have more computing power than the rest of the network combined, which is an extremely difficult task, and would be very costly to do so.

**Run 3 control, step 150** (sample 0; RoBERTa 47% AI, EditLens-3B 100% AI, 318 words)

> Blockchain technology is a decentralized digital ledger that is designed to be highly resistant to tampering. It achieves this through a combination of cryptographic hashing, decentralization, and consensus mechanisms.
> 
> Each block in the blockchain contains a list of transactions or data, along with a unique identifier called a "hash." The hash is a string of characters that is generated by a cryptographic algorithm based on the contents of the block. If any of the data in the block is altered, the hash will change. This makes it easy to detect any unauthorized changes to the data in the block.
> 
> In addition to the hash of the current block, each block also contains the hash of the previous block in the chain. This creates a link between blocks, forming a chain of blocks. If someone tries to alter the data in a block, they would also have to change the hash of that block. However, this would cause a discrepancy between the hash of the altered block and the hash of the next block in the chain, which would break the chain and make the tampered data obvious.
> 
> Another key feature of blockchain technology is its decentralized network of nodes. Each node in the network maintains a copy of the blockchain and participates in the validation of new blocks. When a new block is added to the blockchain, it must be validated by a majority of the nodes in the network before it can be accepted as part of the blockchain. This makes it extremely difficult for any single entity to alter the blockchain, as they would need to control more than 50% of the nodes in the network to do so.
> 
> Overall, blockchain technology provides a secure and tamper-resistant way to record and store data. Its use of cryptographic hashing, decentralization, and consensus mechanisms makes it very difficult for anyone to alter the data in the blockchain without detection.

### p0346

**Prompt:** How do railway signalling systems prevent collisions? Explain it in 150 to 300 words for a curious reader without a technical background. Write in plain prose paragraphs, without headings, bullet points, code or equations.

**Start (Gen 1-SFT)** (sample 0; RoBERTa 4% AI, EditLens-3B 6% AI, 692 words)

> There are a number of different ways that railways prevent collisions. 
> 
> Firstly, there are a number of ways to prevent trains from colliding with each other. One way is to have a system that allows trains to communicate with each other, and to know where the other trains are. This is done by having a system that allows trains to communicate with each other, and to know where the other trains are. This is done by having a system that allows trains to communicate with each other, and to know where the other trains are. This is done by having a system that allows trains to communicate with each other, and to know where the other trains are. 
> 
> Another way is to have a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. 
> 
> There are also ways to prevent trains from colliding with each other, and with other trains. One way is to have a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. 
> 
> Another way is to have a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. 
> 
> There are also ways to prevent trains from colliding with each other, and with other trains. One way is to have a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. 
> 
> Another way is to have a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. 
> 
> There are also ways to prevent trains from colliding with each other, and with other trains. One way is to have a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they are going. This is done by having a system that allows trains to know where they are, and to know where they

**Run 3 humanization, step 150** (sample 0; RoBERTa 1% AI, EditLens-3B 7% AI, 335 words)

> Railway signalling systems are designed to allow trains to share the tracks in a safe manner. There are a number of ways to do this, and they are all based around the concept of keeping track of where trains are, and ensuring that only one train is on a section of track at any one time. 
> 
> The most basic way of doing this is with signals that are mounted along the track that a train is approaching. These signals will be either red, yellow or green, and will be visible to the train crew from a distance. The colour of the signal tells the train crew whether or not they are allowed to proceed, and at what speed they must proceed. The signals are placed in such a way that the train crew will have a long enough distance to stop their train if they are required to do so. 
> 
> In addition to the signals, there are a number of ways to ensure that the train crew is aware of the presence of other trains. One such method is to have the train crew radioing in their location to a central control centre, and the control centre keeping track of where each train is, and relaying this information to the train crews. In addition, there are ways to automatically detect the presence of a train on a section of track, and to alert the train crew of the presence of a train ahead of them. 
> 
> There are also ways to prevent a train from starting if there is a train ahead of it, and ways to automatically slow or stop a train if it is going too fast for the conditions, or if there is a train ahead of it that is not stopping. 
> 
> In addition to all of this, there are a number of rules that train crews are required to follow, and a number of ways to prevent trains from entering a section of track that is being worked on by maintenance crews.

**Run 3 control, step 150** (sample 0; RoBERTa 5% AI, EditLens-3B 100% AI, 280 words)

> Railway signalling systems are a complex network of devices and procedures that are used to control the movement of trains on a track. The main goal of these systems is to ensure that trains are able to travel safely and efficiently without colliding with each other or with other obstacles on the track.
> 
> One of the key components of railway signalling systems is the use of track circuits. These are electrical circuits that run along the rails and are used to detect the presence of a train on a particular section of track. When a train is detected on a section of track, the track circuit sends a signal to a control center, which then uses this information to determine the route that the train should take.
> 
> Another important component of railway signalling systems is the use of signals. These are physical devices that are placed along the tracks and are used to communicate information to train operators. Signals can be either visual or auditory, and they indicate to the train operator whether it is safe to proceed or if they need to stop.
> 
> In addition to track circuits and signals, railway signalling systems also use a variety of other technologies to help prevent collisions. For example, many railway systems use automatic train control systems, which use sensors and other devices to monitor the speed and location of trains and to automatically apply the brakes if a collision is imminent.
> 
> Overall, railway signalling systems are a critical part of the safety infrastructure of the railway network. They use a combination of advanced technology and well-established procedures to ensure that trains are able to travel safely and efficiently on the tracks.

### p0387

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

**Start (Gen 1-SFT)** (sample 0; RoBERTa 4% AI, EditLens-3B 92% AI, 285 words)

> A thermostat is a control device that maintains the temperature of a space at a steady level by turning on and off the heating or cooling system. 
> 
> It works by having a temperature sensor that detects the temperature of the room. The thermostat is set to a specific temperature that you want the room to be. If the temperature of the room goes below the set temperature, the thermostat will turn on the heating system. The heating system will run until the temperature of the room reaches the set temperature, at which point the thermostat will turn off the heating system. The same process happens when the temperature of the room goes above the set temperature. The thermostat will turn on the cooling system and it will run until the temperature of the room reaches the set temperature, at which point the thermostat will turn off the cooling system. 
> 
> This cycle of turning the heating or cooling system on and off is what keeps the temperature of the room at a steady level. The thermostat is designed to be very sensitive to temperature changes, so it can detect even small changes in the temperature of the room and respond accordingly. 
> 
> The thermostat is a very important part of a home's heating and cooling system. Without it, it would be very difficult to maintain a comfortable temperature in the home. The thermostat allows you to set the temperature to a level that is comfortable for you, and it will automatically adjust the heating or cooling system to maintain that temperature. This means that you don't have to worry about the temperature of the room fluctuating too much, as the thermostat will do the job for you.

**Run 3 humanization, step 150** (sample 0; RoBERTa 3% AI, EditLens-3B 4% AI, 264 words)

> A thermostat is a control device that is used to maintain a steady temperature in a room or a building. 
> 
> It works by using a temperature sensor, usually a bimetallic strip or a thermistor, that is capable of detecting the temperature of the room that it is in. The thermostat is connected to a heater or air conditioner and is capable of turning the heater or air conditioner on or off depending on the temperature that it is set to. 
> 
> For example, let's say that you have the thermostat set to 70 degrees Fahrenheit. If the temperature in the room drops below 70 degrees Fahrenheit, the thermostat will detect this and will cause the heater to turn on. The heater will run until the temperature in the room reaches 70 degrees Fahrenheit, at which point the thermostat will turn the heater off. 
> 
> If the temperature in the room were to rise above 70 degrees Fahrenheit, then the thermostat will detect this and will cause the air conditioner to turn on. The air conditioner will run until the temperature in the room drops to 70 degrees Fahrenheit, at which point it will turn off. 
> 
> In this way, the thermostat is capable of keeping the temperature in the room relatively constant. The thermostat is not a very precise control system, and the temperature in the room will vary by a few degrees depending on how well insulated the room is, and how much heat is being added to the room by people, or by the sun. 
> 
> In any case, the thermostat is a very convenient and effective method of temperature control.

**Run 3 control, step 150** (sample 0; RoBERTa 68% AI, EditLens-3B 100% AI, 285 words)

> A thermostat is a control device that maintains a steady temperature in a room by turning a heater or air conditioner on or off. It does this by sensing the temperature of the room and comparing it to a setpoint, which is the temperature that the user wants the room to be at.
> 
> When the temperature in the room drops below the setpoint, the thermostat signals the heater to turn on. The heater then begins to generate heat, causing the temperature in the room to rise. As the temperature rises, the thermostat continues to monitor the temperature until it reaches the setpoint. At this point, the thermostat signals the heater to turn off. The heater then stops generating heat, and the temperature in the room begins to stabilize.
> 
> Similarly, if the temperature in the room rises above the setpoint, the thermostat signals the air conditioner to turn on. The air conditioner then begins to cool the room, causing the temperature to drop. As the temperature drops, the thermostat continues to monitor the temperature until it reaches the setpoint. At this point, the thermostat signals the air conditioner to turn off.
> 
> One of the key features of a thermostat is that it can maintain a steady temperature in the room even as external factors, such as the weather or the number of people in the room, change. It does this by continuously sensing the temperature and adjusting the heating or cooling system as needed.
> 
> Overall, a thermostat is a simple but effective device for maintaining a comfortable temperature in a room. It allows users to set the temperature they want and then automatically controls the heating or cooling system to keep the room at that temperature.

### p0405

**Prompt:** A friend asks you: "How does a central bank use interest rates to control inflation?" Write them an explanation of 150 to 300 words in ordinary paragraphs, with no headings, bullet points, code or equations.

**Start (Gen 1-SFT)** (sample 0; RoBERTa 23% AI, EditLens-3B 99% AI, 306 words)

> The central bank is the entity responsible for the control of inflation. Inflation is the rate at which the general level of prices for goods and services is rising, and, subsequently, the purchasing power of currency is falling. The central bank has several tools at its disposal to control inflation, and the interest rate is one of them.
> 
> When the central bank raises interest rates, it makes borrowing more expensive for consumers and businesses. This leads to a decrease in spending, as consumers and businesses are less likely to take on debt when the cost of borrowing is high. As a result, demand for goods and services decreases, which helps to slow down the rate of inflation. 
> 
> On the other hand, when the central bank lowers interest rates, it makes borrowing cheaper for consumers and businesses. This encourages spending, as consumers and businesses are more likely to take on debt when the cost of borrowing is low. As a result, demand for goods and services increases, which can lead to an increase in inflation.
> 
> The central bank also uses interest rates to influence the amount of money in circulation. When the central bank raises interest rates, it becomes more attractive for consumers and businesses to save money, rather than spend it. This leads to a decrease in the amount of money in circulation, which helps to slow down the rate of inflation. Conversely, when the central bank lowers interest rates, it becomes less attractive for consumers and businesses to save money, which leads to an increase in the amount of money in circulation and can lead to an increase in inflation.
> 
> The central bank carefully considers the economic conditions and the potential impact of its actions before making any changes to interest rates. The goal is to maintain a balance between economic growth and price stability.

**Run 3 humanization, step 150** (sample 0; RoBERTa 2% AI, EditLens-3B 3% AI, 282 words)

> The central bank is the bank that is in charge of the money supply in the economy, and as such it is the bank that is in charge of inflation. Inflation is the rate at which the price level of goods and services is increasing. 
> 
> Inflation is generally caused by too much money in the economy, or alternatively by the money in the economy growing faster than the growth of output in the economy. The central bank has several tools that it can use to influence the amount of money in the economy, and the interest rate is one of them. 
> 
> The interest rate is the cost of borrowing money, so when the central bank increases the interest rate, it is more expensive for individuals and businesses to borrow money, and so they will borrow less, and spend less. This will cause a slowdown in the economy, and will cause the demand for goods and services to slow, and so will cause a reduction in inflation. 
> 
> Conversely, when the central bank lowers the interest rate, it is cheaper for individuals and businesses to borrow money, and so they will borrow more, and spend more, causing an increase in economic activity, and causing an increase in inflation. 
> 
> In addition to this, the central bank can influence the amount of money in the economy by influencing the interest rate that banks charge each other for short term loans, known as the federal funds rate, or by influencing the amount of money that banks have to lend out, known as the reserve requirement. 
> 
> In addition, the central bank can also influence inflation by buying or selling government securities, which is known as open market operations.

**Run 3 control, step 150** (sample 0; RoBERTa 12% AI, EditLens-3B 100% AI, 308 words)

> The central bank is responsible for setting the interest rate, which is the cost of borrowing money. When the central bank raises the interest rate, it becomes more expensive for banks to borrow money from the central bank, and therefore more expensive for individuals and businesses to borrow money from banks. This can lead to a reduction in spending and investment, as people and businesses are less likely to take on debt when interest rates are high. This can help to slow down economic growth and reduce the amount of money in circulation, which can help to control inflation.
> 
> On the other hand, when the central bank lowers the interest rate, it becomes cheaper for banks to borrow money from the central bank, and therefore cheaper for individuals and businesses to borrow money from banks. This can lead to an increase in spending and investment, as people and businesses are more likely to take on debt when interest rates are low. This can help to stimulate economic growth and increase the amount of money in circulation, which can help to prevent deflation.
> 
> The central bank also uses interest rates to influence the exchange rate of the currency. When the central bank raises interest rates, it can lead to an increase in demand for the currency, as investors seek to take advantage of the higher returns on investments in that currency. This can lead to an appreciation of the currency, which can make exports more expensive and imports cheaper, which can help to reduce inflation.
> 
> Overall, the central bank uses interest rates as a key tool for managing the economy and controlling inflation. By adjusting interest rates, the central bank can influence the amount of money in circulation, the cost of borrowing, and the exchange rate of the currency, all of which can have a significant impact on inflation.

