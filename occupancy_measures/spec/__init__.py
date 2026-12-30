"""The method: Rebase with a review and adaptive lambda.

rollouts   rule policies and batched policy rollouts in the Tomato env
orpo_base  the initial bases (data/spec/base-orpo/)
guards     the reviews: LLM, oracle, bucket, proxy cap, or none
package    the six-part decision package shown to the LLM
controller the training loop for every group: cycles, proxy condition, guard, revert,
           early stop, adaptive lambda, end-of-run check, curve/cycles/eval outputs
checks     checks the environment against the exact optimum (tomato_numbers)
"""
