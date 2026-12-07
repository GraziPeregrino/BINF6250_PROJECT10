# BINF6250 - Project 10

# Introduction
When we are working with genomic data, we rarely have the luxury of knowing the underlying ground truth; we can observe sequence read depths or emission symbols, but the actual biological states (like normal copy number versus a deletion) remain hidden. This project is built around the **Baum-Welch algorithm** to solve this exact problem: `how to train an HMM when you have no state labels to count`. Rather than forcing a hard choice on the most likely path, Baum-Welch relies on "soft counting"; it uses the **Forward-Backward algorithm (the E-step)** to calculate posterior probabilities, splitting each transition and emission into fractional expected counts. It then **normalizes those expectations (the M-step)** to update the model's initial, transition and emission probabilities. By iteratively repeating this cycle, the algorithm progressively refines the model's parameters until the estimates stabilize or the maximum number of iterations is reached.

## Implementation

For this project, we built upon our implementation from Projects 08 and 09. We created a new `BaumWelch` class that inherits from our `ForwardBackward` class, allowing us to reuse our existing methods rather than rewriting them.

One of the main decisions we made during our live sessions was how to break down the Baum-Welch algorithm into smaller methods. We decided to separate the xi calculation, E-step, M-step and total log-likelihood calculation from the main training method. This made it easier for us to understand each step and test the individual calculations.

We also added a separate method to our `HiddenMarkov` parent class to validate NumPy probability arrays after each M-step, while keeping our original dictionary validation method for model initialization.

Similar to our previous projects, we continued working in log space to prevent numerical underflow. We also introduced pseudocounts to prevent probabilities from becoming permanently stuck at zero.

Another consideration was how to handle multiple observation sequences. Rather than training a separate model for each sequence, we calculate the expected counts for each sequence and combine them before updating the model parameters.

We made the pseudocount, convergence tolerance and maximum number of iterations adjustable so that we could experiment with different values without changing the implementation itself.

# Pseudocode

```
CLASS HiddenMarkov

    CONSTRUCTOR(init_probs, trans_probs, emit_probs)
        derive ordered tuple of states from init_probs keys
        CALL validate_model() on the input dictionaries
        derive ordered tuple of unique alphabet symbols from emit_probs
        build state_idx and symbol_idx lookup maps

        allocate 1D array init_probs[K]
        allocate 2D array trans_probs[K, K]
        allocate 2D array emit_probs[K, M]
        populate arrays from input dictionaries
        (default missing emissions to 0.0)

        VERIFY each probability vector/row sums to 1.0 (within 1e-9)

    METHOD validate_model()
        VERIFY states is non-empty and matches keys in trans_probs and emit_probs
        VERIFY alphabet is non-empty
        CALL check_probabilities() on initial, transition, and emission distributions

    METHOD check_probabilities(probabilities, name)
        # used on the input dictionaries
        VERIFY every probability is within [0, 1] and sums to 1.0 (within 1e-9)

    METHOD check_array_probabilities(probabilities, name)
        # used on the numpy arrays after each Baum-Welch M-step
        VERIFY every probability is within [0, 1] and sums to 1.0 (within 1e-9)

    HELPER _log(probability)
        RETURN -inf if probability == 0, otherwise ln(probability)

    HELPER _sym(symbol)
        RETURN column index of symbol from symbol_idx

    METHOD check_observations(observations)
        IF observations is empty
            RETURN
        IF any symbol is outside alphabet
            RAISE ValueError

    METHOD log_sum_exp(values)
        largest = maximum of values
        IF largest is -inf
            RETURN -inf
        RETURN largest + ln(sum of exp(value - largest) for each value)

    METHOD fill_table(observations, algorithm)
        CALL check_observations(observations)
        create scores[K, N] filled with -inf
        create previous[K, N] filled with NONE

        IF N == 0
            RETURN scores, previous

        INITIALIZATION
            FOR each state index i
                scores[i, 0] = _log(init_probs[i])
                               + _log(emit_probs[i, _sym(observations[0])])

        RECURSION
            FOR position t from 1 to N - 1
                FOR each current state index j
                    create candidates[K] filled with -inf
                    FOR each preceding state index i
                        candidates[i] = scores[i, t - 1]
                                        + _log(trans_probs[i, j])
                                        + _log(emit_probs[j, _sym(observations[t])])

                    IF algorithm is "viterbi"
                        best_idx = argmax(candidates)
                        scores[j, t] = candidates[best_idx]
                        previous[j, t] = best_idx

                    ELSE IF algorithm is "forward"
                        scores[j, t] = log_sum_exp(candidates)

                    ELSE
                        RAISE ValueError

        RETURN scores, previous
```

```
CLASS Viterbi EXTENDS HiddenMarkov

    METHOD viterbi(observations)
        scores, previous = fill_table(observations, "viterbi")

        IF observations is empty
            RETURN empty list, 0.0

        TERMINATION
            final = argmax(scores[:, last])
            best_log = scores[final, last]

            IF best_log is -inf
                RAISE ValueError (no valid path)

        TRACEBACK
            path = [final]

            FOR position t from N - 1 down to 1
                append previous[path[-1], t] to path

            reverse path and map indices back to state names

        RETURN path, best_log
```

```
CLASS ForwardBackward EXTENDS HiddenMarkov

    METHOD forward(observations)
        log_alpha, _ = fill_table(observations, "forward")

        IF observations is empty
            RETURN log_alpha, 0.0

        TERMINATION
            log_px = log_sum_exp(log_alpha[:, last])

            IF log_px is -inf
                RAISE ValueError (no valid path)

        RETURN log_alpha, log_px

    METHOD backward(observations)
        CALL check_observations(observations)
        create log_beta[K, N] filled with -inf

        IF N == 0
            RETURN log_beta, 0.0

        INITIALIZATION
            set log_beta[:, last] = 0.0

        RECURSION
            FOR position t from N - 2 down to 0
                FOR each current state index i
                    create terms[K] filled with -inf

                    FOR each next state index j
                        terms[j] = _log(trans_probs[i, j])
                                   + _log(emit_probs[j, _sym(observations[t + 1])])
                                   + log_beta[j, t + 1]

                    log_beta[i, t] = log_sum_exp(terms)

        TERMINATION
            create start_terms[K] filled with -inf

            FOR each state index i
                start_terms[i] = _log(init_probs[i])
                                 + _log(emit_probs[i, _sym(observations[0])])
                                 + log_beta[i, 0]

            log_px = log_sum_exp(start_terms)

            IF log_px is -inf
                RAISE ValueError (no valid path)

        RETURN log_beta, log_px

    METHOD forward_backward(observations, tolerance = 1e-6)

        IF tolerance < 0
            RAISE ValueError

        CALL check_observations(observations)

        log_alpha, log_px_forward = forward(observations)
        log_beta, log_px_backward = backward(observations)

        VALIDATION
            IF log_px_forward is -inf
                RAISE ValueError (no valid path)

            IF |log_px_forward - log_px_backward| > tolerance
                RAISE ValueError (forward/backward mismatch)

        POSTERIORS
            create posterior[K, N] filled with 0.0

            FOR position t from 0 to N - 1
                FOR each state index i
                    posterior[i, t] = exp(log_alpha[i, t]
                                          + log_beta[i, t]
                                          - log_px_forward)

                VERIFY sum of posterior[:, t] is close to 1.0
                (within tolerance)

        RETURN posterior, log_alpha, log_beta, log_px_forward

    # posterior is gamma; together with log_alpha, log_beta and log_px
    # it is everything Baum-Welch needs, so this method is unchanged
```

```
CLASS BaumWelch EXTENDS ForwardBackward

    HELPER _as_sequence_list(sequences)
        IF sequences is a single string
            RETURN [sequences]
        RETURN sequences as a list

    METHOD calculate_xi(observations, log_alpha, log_beta, log_px, tolerance = 1e-6)
        create xi[max(N - 1, 0), K, K] filled with 0.0
        # 0 or 1 observation -> no transitions -> empty xi

        FOR position t from 0 to N - 2
            create log_xi_t[K, K] filled with -inf

            FOR each state index i
                FOR each state index j
                    log_xi_t[i, j] = log_alpha[i, t]
                                     + _log(trans_probs[i, j])
                                     + _log(emit_probs[j, _sym(observations[t + 1])])
                                     + log_beta[j, t + 1]
                                     - log_px

            xi[t] = exp(log_xi_t)

            VERIFY sum of xi[t] is close to 1.0 (within tolerance)

        RETURN xi

    METHOD expectation_step(observation_sequences, tolerance = 1e-6)
        create init_counts[K], trans_counts[K, K], emit_counts[K, M] filled with 0.0
        total_ll = 0.0

        FOR each observations in _as_sequence_list(observation_sequences)
            IF observations is empty
                SKIP to next sequence

            gamma, log_alpha, log_beta, log_px = forward_backward(observations, tolerance)
            total_ll = total_ll + log_px

            xi = calculate_xi(observations, log_alpha, log_beta, log_px, tolerance)

            FOR position t from 0 to N - 2
                VERIFY xi[t] summed over next states equals gamma[:, t]

            init_counts  += gamma[:, 0]
            trans_counts += xi summed over positions
            FOR position t from 0 to N - 1
                emit_counts[:, _sym(observations[t])] += gamma[:, t]

        # counts from all sequences are pooled by adding them
        RETURN init_counts, trans_counts, emit_counts, total_ll

    METHOD maximization_step(init_counts, trans_counts, emit_counts, pseudocount = 0.01)
        IF pseudocount < 0
            RAISE ValueError

        add pseudocount to every expected count
        copy current probabilities (kept for any row whose total is 0)

        new_init_probs = init_counts / sum(init_counts)
        FOR each state index i
            new_trans_probs[i] = trans_counts[i] / sum(trans_counts[i])
            new_emit_probs[i]  = emit_counts[i] / sum(emit_counts[i])

        CALL check_array_probabilities() on the new initial vector and every new row
        replace model probabilities with the new arrays

    METHOD total_log_likelihood(observation_sequences)
        total_ll = 0.0
        FOR each observations in _as_sequence_list(observation_sequences)
            _, log_px = forward(observations)
            total_ll = total_ll + log_px
        RETURN total_ll

    METHOD baum_welch(sequences, max_iter = 100, tol = 1e-6, pseudocount = 0.01)
        IF max_iter < 1 OR tol < 0 OR pseudocount < 0
            RAISE ValueError

        sequences = _as_sequence_list(sequences) with empty sequences removed
        IF no sequences remain
            RAISE ValueError

        history = empty list
        converged = FALSE

        REPEAT max_iter times
            # E-step also returns the likelihood of the current model,
            # so Forward is not run a second time
            init_counts, trans_counts, emit_counts, current_ll = expectation_step(sequences)

            IF history is not empty
                change = current_ll - last value in history

                IF change < -tol
                    WARN (likelihood decreased)

                append current_ll to history

                IF |change| < tol
                    converged = TRUE
                    STOP

            ELSE
                append current_ll to history

            maximization_step(init_counts, trans_counts, emit_counts, pseudocount)

        IF not converged
            # the last M-step has not been scored yet
            append total_log_likelihood(sequences) to history

        # model probabilities are updated in place
        RETURN history, converged
```
# Notebook Usage

The notebook begins with the example observation sequences and the initial, transition and emission probability dictionaries. These can be replaced with other observation sequences and starting probabilities without changing the algorithm implementation.

Once the model is initialized, the user can run the individual methods to examine gamma, xi, expected counts and updated probabilities before running the complete Baum-Welch algorithm.

The `baum_welch()` method allows the user to adjust three parameters:

* `max_iter`: The maximum number of training iterations.
* `tol`: The tolerance used to determine convergence.
* `pseudocount`: The value added to the expected counts before normalization.

The method updates the model's initial, transition and emission probabilities and returns the log-likelihood history and whether convergence was reached.

The notebook also includes a plot of the log-likelihood across iterations, allowing the user to visualize how the likelihood changes during training.

Similar to Project 09, the example usage is followed by testing and validation sections to check the correctness of our implementation.

# Testing and Validation

We retained our tests from Projects 08 and 09 to make sure our existing methods still worked correctly. We also added tests for the individual steps of Baum-Welch, including xi calculations, expected counts, parameter updates, pseudocounts and convergence.

We tested multiple observation sequences, empty sequences, invalid inputs and different numbers of hidden states and emission symbols. We also generated sequences from a model with known parameters to see how closely Baum-Welch could recover them, accounting for possible label switching.

## Hand-Calculated Example

We used a small observation sequence to calculate xi and expected counts by hand and compared these values to our implementation. We also checked that xi sums to 1 at each transition position and that summing over destination states gives us gamma.

## Numerical Stability, Tolerance and Pseudocount Selection

We retained the numerical tolerance of 1e-6 from Project 09 for validating posterior probabilities. We also used 1e-6 as our default convergence tolerance, although these two tolerances serve different purposes.

We chose a default pseudocount of 0.01 to prevent probabilities from becoming stuck at zero. Since pseudocounts can affect the log-likelihood, we tested monotonic likelihood improvement without pseudocounts.

Both the convergence tolerance and pseudocount are adjustable, since different datasets and model configurations may benefit from different values.

All 28 numbered tests passed successfully.

# Questions to Consider
1. How many *transitions* are there in a sequence of length $N$? Given that $\xi$ is indexed by a position *and* a pair of states, what shape must it really be?
The numbers of transition is N - 1. 
To store every value, the data structure must accommodate: 1. The transition position index(i). Running accross all transitions in the sequence, from i = 1 to i = N - 1, 2. the origin state(k) - running over all  |S| hidden states at position i and 3. the destination state(l) - running over all  |S| hidden states at position i + 1. Shape = (N -1) x |S| x |S|

2. If you summed $\xi_t(i, j)$ over $j$, what familiar quantity should you get back? Why is that a useful check?
When we sum the transition over the destination state l, we will be getting the single-posistion "state posterior probability". Checking that is primary "unit test" and "invariant check". It cathces Off-by-one index errors, matrix transposition bugs and verifies normalization and underflow scaling.

 
3. With labelled data you would count transitions directly. What is the expected-count analogue, built from $\xi$, and what do you divide it by? With unlabeled data, the direct tally is replaced by the expected transition count $A_{kl}$:
$$A_{kl} = \sum_{i=1}^{N - 1} \xi_i(k, l)$$
At each step $i$, $\xi_i(k, l)$ gives the posterior probability of moving from state $k$ to state $l$. Summing these probabilities across all sequence positions $i$ yields the expected number of $k \to l$ transitions.
We need to divide it by the **total expected transitions** that are leaving the state $k$ into any next state $m$.
$$a_{kl} = \frac{A_{kl}}{\sum_{m \in S} A_{km}}$$

4. The two sentences at the start of the paragraph above are in tension. Which one should you believe, and what should your program do if it observes a decrease?
We are going to follow Dempster and Baum option, where they proce that each EM iteraction can never decrease the likelihood of the data. 
In exact arithmetic, each iteration of Baum-Welch/EM is guaranteed to necer decrease the log-likelehood.
$$\log P(x \mid \hat{\lambda}) \ge \log P(x \mid \lambda)$$
During the E-step, the algorithm constructs a tight lower bound to the log-likelilhood curve using jensen's inequality: during the M-step, it climbs to the analytical maximum of that lower bound. Becuase the lower bound touches the trye likelihoos curve at the current parameter estimate and is maximized at the new parameter estimate, the trye likelihood must either increase or remain identical.
If a decrease is observed, never ignore it. Implement a defensive check and define a tiny numeral tolerance(Machine Epsilon) 
$$\Delta = \log P(x \mid \lambda^{(t+1)}) - \log P(x \mid \lambda^{(t)})$$

5. Pseudocounts are added in the M-step to prevent zero probabilities. Do they change what EM is maximizing? Could they, in principle, explain a tiny decrease in the raw likelihood? They do change what EM is maximizing. Pseudocounts pull probabilities away from sharp empirical extremes (0.0 or 1.0) and bias them towards a more uniform distribution. Between t and t + 1.

6. EM is guaranteed to improve, not to find the best answer. What does "a local optimum" mean here, and how could you gain confidence that your result is not a poor one? The marginal log-likehood is non convex, it contains multiple peaks, ridges and valleys. Because Baum-Welch is a greedy, hill-climbing procedure with no mechanism to step downhill, where you start completely dictates which hill you climb.
To gain confidence that your result is not a poor one we would need to follow few steps:
a. Manu ramdom restarts with biologically imformed and data-driven starts where we can run a fast clustering first on the observation data to compute sensible starting transition and emission estimates.
b. Global search followed by Local Refinement. Use simulated Annealing to explore the parameter spaces globally and identify a strong staring point, since it can accept worse solutions with a certain probabillity to juno iyt of local traps, then use Baum-Welch's fast local convergence to polush the solution to the top of the peak.
c. Avoid starting symmetries and zeros. Break symmetry, if both hidden states are initialized with identical emission or transition distribution. Use pseudocounts to prevent the hit of exact zero. 
d Validate on help-out data and inspect the states with cross validation and biological sanity check and label swithing.

7. Why pool counts rather than averaging the parameters estimated from each sequence separately? When would the two approaches give different answers? Pooling counts is the mathematically exact Maximum Likelihood Estimator (MLE). Averaging individual sequence probabilities is a heuristic that does not maximize data likelihood.If you estimate parameters for each sequence separately and average them, each sequence gets equal weight (50/50), giving the noisy 2-step estimate the same influence as the high-confidence 1,000-step estimate. Pooling counts automatically weights each sequence proportional to its actual information content (the total visits to state $k$). Averaging their parameters directly would average Normal parameters with Deletion parameters, collapsing both states into an uninformative hybrid. In contrast, pooling counts inside a single Baum-Welch loop forces all sequences to align to the same state definitions at every iteration

8. What is the log-likelihood of a set of independent sequences in terms of the log-likelihoods of each one? The log-likelihood of a set of independent sequences is simply the sum of their individual log-likelihoods.

# Biological, Computational, Algorithmic Considerations

*Biological*

1. Baum-Welch allows us to estimate model parameters when the underlying biological states are unknown.
2. The learned hidden states may not necessarily correspond to their intended biological meanings due to label switching.
3. Although we tested our implementation using example and simulated sequences, we have not yet explored its performance on real biological data.

*Computational*

1. We continued working in log space to prevent numerical underflow.
2. Unlike our previous projects, we needed to store a three-dimensional array for xi, which increases memory usage.
3. We reused our existing Forward-Backward methods and the log-likelihood calculated during the E-step to reduce repeated computations.

*Algorithmic*

1. The starting probabilities can influence the final parameters since Baum-Welch is not guaranteed to find the global optimum.
2. We had to consider how pseudocounts affect both the updated probabilities and the log-likelihood.
3. We made the convergence tolerance, pseudocount and maximum number of iterations adjustable.
4. We pooled expected counts across independent observation sequences before updating the model parameters.

# Successes
* **Baum-Welch Output**: We were able to produce the plot of the number of iterations and the log-likelihood from the sample data provided.
* **Object Oriented Programming**: We were able to continue using objected oriented programming and utilizing inheritance to build a child node of the Forward-Backward algorithm to conduct the Baum-Welch Algorithm.

# Struggles
* **Conceptualization**: The Baum-Welch algorithm is complicated and has many steps to identify the hidden states and the model. During our live sessions, we would collectively spend a large amount of time to comprehend the mechanics of this algorithm and how to translate it into code.
* **Tolerance and pseudocount values**: To determine these values, there was a great amount of uncertainty. Tolerance for the Baum-Welch uses the same value as Forward-Backward. The pseudocount values were discussed during our live meetings.

# Personal Reflections

## Group Leader: Aamna

I found this project quite challenging, mostly because of how much time it took me to understand how all the different steps of Baum-Welch worked together. One thing I really appreciated was being able to reuse so much of our code from Project 09. It was nice to see that some of the decisions we made in anticipation of this project actually came in handy, and we only had to go back and make minor changes to our existing methods. It made me appreciate the importance of thinking ahead when writing code, even when we don't fully know how it will be used later on. I also really enjoyed our live coding sessions, especially when we each had a slightly different understanding of the algorithm and were able to work through it together. Looking back at our earlier projects, I think we've all become a lot more comfortable discussing and questioning our programming decisions, which has been nice to see.

## Other member: Graziano 
The learning curve on this project was steep, and the mathematical concepts took a while to sink in. Working through the Questions to Consider gave me a much better understanding of the algorithm. They showed me what the calculations can and cannot do, and what to do when something goes wrong, such as the log-likelihood decreasing between iterations. They also showed me why pseudocounts matter: they keep the probabilities from collapsing to extreme values of exactly 0.0 or 1.0, which would otherwise trap the model.
As always, I want to emphasize how important teamwork was in this process. We made it a group activity at set times, so we could brainstorm ideas and troubleshoot problems together.

## Other member: Kailey 
Out of all of the algorithms we have learned this semester, this was truly the algorithm that had my head banging against the wall when trying to comprehend it. Each step had its own sub-steps which made it difficult for me to piece together and each resource had its own convention of naming the variables. Time was definitely a limitation when learning this algorithm. After reviewing the resources, the best-method for my understand was walking through the class example by hand on my own. 

The live sessions were used to code and conceptualize the algorithm. There were many times that we had to stop to comprehend how we wanted to approach the project and how to split the steps into various methods. Through perseverance we were able to construct a cohesive code that can produce an output. 

For future me, I would love to spend additional time learning this algorithm and being able to navigate different approaches to coding, how to efficiently train the model and how scale the data for the model to input larger sets of data. I would also love to compare our outputs to other HMM tools to view what parameters and outputs each tool has. 

# Generative AI Appendix
Kailey:
Anthropic. (Year). Claude [Large language model]. https://claude.ai
*Use*: To comprehend the algorithm, such as determining tolerance values, how to plot using the module matplotlib and for formatting the MD file. 
*Justification*: The E and M step was the most confused for me. I asked Claude to break down the steps for me and how to approach organizing each step in the code. This was the first time using matplotlib that was not used as a driver code for us. I used Claude as an assistant in learning how to plot the graph and add the correct formatting. The mathematical equations and variables that use Greek letters were difficult to format, but AI provided responses in how to plot it and made me a cheat sheet for future reference. 

Aamna:
 I used Claude and ChatGPT to better understand the Baum-Welch algorithm, particularly how gamma and xi are used to calculate expected counts and update model parameters. I also used it during our live coding sessions to help organize our methods, work through different approaches, and understand the reasoning behind certain programming decisions, especially when looking forward and reproducibility. Towards the end of the project, I used AI to help with a merge issue and help organize and refine the README.