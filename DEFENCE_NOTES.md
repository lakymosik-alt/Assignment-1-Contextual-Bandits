# Defence preparation — Assignment 1

## 30-second overview
I modelled content recommendation as a contextual bandit. Each visit provides four synthetic features plus an intercept. The agent chooses one of nine content items and receives only a binary click/no-click reward. I compared classical epsilon-greedy with Linear epsilon-greedy, LinUCB and Linear Thompson Sampling in stationary, sudden-shift and gradual-drift environments.

## Key questions and answers

**1. Why is this a contextual bandit, not an MDP?**  
The current context is observed before each decision, but the selected action does not control a transition to a future state. The objective is to maximize immediate click rewards under partial feedback, not long-horizon state value.

**2. What are context, action and reward?**  
Context is the four-dimensional feature vector with an appended intercept; action is one of nine content arms; reward is 1 for a click and 0 otherwise.

**3. What is the difference between the algorithms?**  
Classical epsilon-greedy ignores context. Linear epsilon-greedy uses arm-specific linear reward models and random exploration. LinUCB adds an uncertainty bonus. Linear Thompson Sampling samples plausible model coefficients and selects the arm with the best sampled score.

**4. Why does LinUCB explore?**  
The term `c * sqrt(x.T @ A_inv @ x)` is large when the model has little information about the current context for an arm. It encourages informative choices.

**5. How does Thompson Sampling explore?**  
It samples coefficients from a Gaussian posterior approximation. Arms with greater parameter uncertainty have more variable sampled scores and can be selected even when their current mean estimate is not highest.

**6. What is regret?**  
At each interaction, expected regret is the best arm's true click probability for that context minus the selected arm's true click probability. The oracle is used only by the evaluator.

**7. Why do old observations slow adaptation after a shift?**  
The required updates accumulate all past observations. After preferences change, pre-shift data still affect the estimates and can pull them toward the old reward function.

**8. What did your experiments show?**  
With seed 242462, LinUCB had the highest mean CTR and lowest mean regret in all three environments. Mean CTR was 78.398% stationary, 77.037% after sudden shift and 91.954% under gradual drift.

**9. What did sensitivity analysis show?**  
The best tested settings were epsilon=0.05 for Linear epsilon-greedy, c=1.0 for LinUCB and v=0.5 for Linear TS. More exploration was not always better.

**10. What is the limitation?**  
The environment is synthetic and the linear methods approximate a sigmoid binary reward process. Results depend on the individual seed and should not be generalized as universal rankings.

## Important implementation detail
The notebook keeps explicit `A` and `b` in the NumPy reference classes. For the full experiment suite it uses the Sherman–Morrison identity to update `A^{-1}` efficiently after a rank-one update. This is mathematically equivalent to recomputing the inverse and makes the 20,000-step experiments practical. The compiled execution path uses Numba; the reference implementations show the algorithms clearly.
