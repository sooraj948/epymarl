We discard temporal info when we just use occupancy histograms

We chose occupancy histograms because they provide a simple, interpretable, and fixed-dimensional summary of each agent's behavior. Unlike learned embeddings, each feature has a clear meaning—the frequency of visiting a particular state-action pair.

Their probability-simplex structure also makes counterfactual substitution straightforward. We could use RNNs or Transformers, which would preserve more temporal information, but would introduce additional complexity and learned representations that are harder to interpret.

Since we're already introducing a nonlinear scoring model and counterfactual reward shaping, we wanted to isolate those contributions first. Our empirical results suggest that even these simple summaries are informative, although we sacrifice temporal ordering and synchronization.




If two trajectories have identical individual occupancy histograms, no nonlinear mixer can distinguish them. That's a genuine limitation. 

However, not all useful coordination information requires exact timing. The mixer can learn dependencies between aggregate behaviors—for example, whether both agents frequently visit regions associated with successful cooperation.

Our empirical results suggest these features are informative in our environments, although they don't prove temporal information is unnecessary.

We could augment the representation with time-binned occupancies or sequence encoders, but we've initially chosen a simpler, interpretable representation to isolate the contribution of our credit-assignment mechanism

