## A Vibesweighted AI

Using GPT-6.3 Astra to write model weights as an unconventional form of training.

## Background

A month ago, [a blog post was released showing how GPT-6 Astra was capable of reading and writing model weights](https://rikiyat.github.io/blog/weight-space-programming/). It's worth reading the entire thing, but what caught my eye the most was experiment 5, where the authors get Astra to produce models from scratch to play Atari games without training. While fascinating, it's also pretty likely that Astra has already encountered models trained to play Atari games in its own training data, so it wasn't exactly going in blind. For the release of GPT-6.3, I decided to try out my own experiment.

I vibescoded a game called Pixel Swarm, where the player has to go around a room and shoot at enemies as they swarm in. A GPT agent is given a description of the game, a model architecture with 10k parameters, and the number of attempts it's allowed to have. Each round, GPT-6.3 Astra modifies the weights of the AI, sees how many enemies it killed (without actually getting gameplay footage), and uses this information in its next attempt. In short, it's model training via mechanical interpretation instead of gradient descent.

## Results

I did 2 runs of this experiment. The first run used medium reasoning while the second used high reasoning. Both experiments used seed 42069 for reproduciblity and gave Astra 10 attempts. However, I ran out of tokens during the high reasoning experiment, so it only ended up getting 6 attempts in. The run with medium reasoning had a best score of 18 kills, while the high reasoning run had a best score of 67 kills. To have a reference point, I trained a model with an identical architecture with Deep-Q Learning to see how vibesweighting holds up to more conventional training. The Deep-Q model took 200,000 training steps to reach a best score of 18 kills, and did not reach 67 kills at any point during a training run with 2,000,000 training steps, capping out at a record score of 43 kills across ~3000 full episodes. The vibesweighting runs held up remarkably well compared to the conventional model, and as frontier models improve, the viability of vibesweighting outside of toy models is probably going to increase as well.

![High reasoning](pixel_swarm_experiments/run_20261213_003755_109288/scores.png)

## Cost-Effectiveness

Understandably, this isn't cost-effective. Frontier models typically require several GPUs to run, while this toy model only required a single GPU for Deep-Q Learning. I wouldn't recommend trying this out for actual applications just yet. Even so, AI labs have a lot of incentive to try and slim down their models to require less compute, so the cost of vibesweighting might become more competitive. Keep in mind that machine learning is very inefficient compared to human learning, since it requires far more data points and far more training steps than we do. By comparison, vibesweighting is sample-efficent, since it only requires a few runs to draw conclusions and make adjustments to the model's weights. I don't think that it's right to say that Astra is showing human style learning here, but the way it learned which weights to adjust are a lot closer to how we would learn it than gradient descent would ever be. If the cost of tokens go down enough, vibesweighting might become cost-effective compared to conventional machine learning techniques.

# How To Reproduce

For GPT agent:
```
python pixel_swarm_gpt_agent.py
python pixel_swarm_gpt_agent.py --reasoning-effort high
```
For Deep-Q Learning model:
```
python pixel_swarm_dqn.py --total-env-steps 2000000
```
Records from my runs can be found in the `pixel_swarm_dqn_runs/` and `pixel_swarm_experiments/` directories.

# How To Play Yourself
If you want to give Pixel Swarm a try:
```
python pixel_swarm_gpt_agent.py --play-human
```
Use WASD to move around and the arrow keys to shoot. Pick up items and try to kill 1000 enemies to win.

# Shameless Self-Plug

I’ve applied to seek the Liberal Party of Canada nomination in Sudbury East—Manitoulin—Nickel Belt, and the party requires me to register 25 donors to be considered. [If you’re willing to contribute to the party’s Victory Fund](https://secure.liberal.ca/VictoryFund?campId=701OM00000WBMXRYA5&edaCampId=701OM00000WBMArYAP&sponsorContactId=003OM00000KB4b3YAD&eda=35104), I’d genuinely appreciate it.
