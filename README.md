# Collision Avoidance for Drones using Neural Networks

Implements Twin Delayed Deep Deterministic Policy Gradient and Soft Actor-Critic RL agents together with a simulation
environment. The agents are build with Torch, while Gymnasium and MuJoCo were used for the environment.

## Configuration Arguments

The default configuration of both agents can be obtained by calling the `.get_default_config()` static function. This
returns an object of `TD3AgentConfig` or `SACAgentConfig` respectively.

| Parameter | Type | Default | Description |
|---|---|---|---|
| `device` | `str` | `"cuda"` | The device where the neural networks are placed. |
| `batch_size` | `int` | `32` | The number of transitions to place in one batch. |
| `num_updates` | `int` | `32` for TD3 / `1` for SAC | The number of agent updates to perform per one environment step. |
| `update_interval` | `int` | `32` | The interval at which actor and soft updates are performed. (exclusive to TD3) |
| `update_noise` | `float` | `0.1` | The standard deviation of the exploration noise used during training. (exclusive to TD3) |
| `noise_clip` | `float` | `0.5` | The maximum noise added to the action. `-noise_clip` is used for the minimum. (exclusive to TD3) |
| `replay_buffer_size` | `int` | `1000000` | The maximum number of transitions the replay buffer can hold. |
| `replay_buffer_prefill_size` | `int` | `256` | The number of transitions to perform randomly before starting training. |
| `replay_buffer_dir` | `pathlib.Path` | `"./td3_buffer"` for TD3 / `"./sac_buffer"` for SAC | The directory where to store the replay buffer. |
| `replay_buffer_prefetch` | `int` | `16` | The number of batches to have available for training. |
| `latent_size` | `int` | `512` | The size of the latent vector to which the observations get compressed. |
| `hidden_size` | `int` | `2560` | The number of neurons per hidden layer. |
| `action_size` | `int` | `4` | The number of neurons in the output layer. |
| `min_action` | `float` | `0.0` | The minimum value an action can attain. |
| `max_action` | `float` | `13.0` | The maximum value an action can attain. |
| `tau` | `float` | `0.995` | The mixing coefficient for the soft updates. |
| `gamma` | `float` | `0.99` | The reward discount factor. |
| `reward_scale` | `float` | `1.0` | A factor to scale the current reward and control its influence on the value of the current state-action pair. |
| `state_encoder_lr` | `float` | `3e-4` | Learning rate of the state encoder network. |
| `actor_lr` | `float` | `3e-4` | Learning rate of the actor/policy network. |
| `critic_lr` | `float` | `3e-4` | Learning rate of the critic/action value network. |
| `alpha_lr` | `float` | `3e-4` | Learning rate of the entropy regularization coefficient. (exclusive to SAC) |
| `save_file` | `pathlib.Path` | `"./chkpts/td3_agent"` for TD3 / `"./chkpts/sac_agent"` for SAC | The path to save temporary checkpoints during training. |

## Update from 01.12.2026

In contrast to the results presented in the final report the TD3 agent is able to train so far that it reaches the truncation
point of the environment. This could only be accomplished by running $32$ update steps per one environment step. This
results in a training time of over eleven days for ca. $1250$ episodes.

![Plots of train and evaluation history.](./assets/plot.png)
