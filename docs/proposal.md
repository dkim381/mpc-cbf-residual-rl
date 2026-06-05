# Project Proposal Notes

This project implements a hybrid trajectory tracking framework:

1. MPC provides the nominal model-based tracking controller.
2. Residual SAC later learns correction actions under disturbances and model mismatch.
3. A CBF safety filter later minimally modifies commands to enforce obstacle avoidance.

The current MVP focuses on validating MPC-only tracking in a simple Python unicycle simulation before adding MuJoCo, CBF, and residual RL.
