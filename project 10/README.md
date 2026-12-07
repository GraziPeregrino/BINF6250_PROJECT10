# Introduction
Description of the project

# Pseudocode
Put pseudocode in this box:

```
# KEEP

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


    # TODO: DISCUSS
    # Our existing model validation works on dictionaries.
    # Baum-Welch will update the numpy probability arrays.
    # Decide whether to add a separate method to validate
    # the updated arrays or reuse check_probabilities().
```

```
# KEEP - if we are keeping this 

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
# KEEP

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


    # NOTE FOR PROJECT 10:
    # posterior is our gamma matrix.
    # We already return everything needed to calculate xi.
    # No need to change the return statement.
```

```
# TODO: ADD Baum-Welch class

CLASS BaumWelch EXTENDS ForwardBackward

    METHOD calculate_xi()
        reuse forward and backward matrices
        create xi array with shape (N-1, K, K)
        calculate probability of each possible transition
        convert from log space
        RETURN xi


    METHOD expectation_step()
        initialize expected initial, transition and emission counts

        FOR each observation sequence
            CALL forward_backward() to get gamma
            CALL calculate_xi()

            use gamma to collect initial and emission counts
            use xi to collect transition counts

        pool expected counts across all sequences

        RETURN expected counts


    METHOD maximization_step()
        add pseudocounts to expected counts
        normalize initial counts
        normalize each row of transition and emission counts
        update model probabilities


    METHOD total_log_likelihood()
        FOR each observation sequence
            CALL forward()
            add sequence log-likelihood to total

        RETURN total log-likelihood


    METHOD baum_welch()
        set tolerance, pseudocount and maximum iterations
        calculate starting log-likelihood

        REPEAT until convergence or maximum iterations
            CALL expectation_step()
            CALL maximization_step()

            calculate new total log-likelihood
            compare with previous log-likelihood
            record likelihood and improvement

            IF significant decrease in likelihood
                # TODO: decide how to handle this

            IF absolute change is below tolerance
                STOP

        RETURN updated probabilities and likelihood history


# TODO: DISCUSS

- Do we want xi to be (N-1, K, K) or (K, K, N-1)?
- Can we reuse our existing validation methods?
- How do we handle multiple observation sequences?
- What pseudocount and tolerance should we use?
- What should we do if likelihood decreases?
- How should we handle empty sequences and zero-count rows?
- Can we avoid recalculating Forward unnecessarily?
- What exactly should Baum-Welch return?
```

# Successes
* **Baum-Welch Output**: We were able to produce the plot of the number of iterations and the log-likelihood from the sample data provided.
* **Object Oriented Programming**: We were able to continue using objected oriented programming and utilizing inheritance to build a child node of the Forward-Backward algorithm to conduct the Baum-Welch Algorithm. 

# Struggles
* **Conceptualization**: The Baum-Welch algorithm is complicated and has many steps to identify the hidden states and the model. During our live sessions, we would collectively spend a large amount of time to comprehend the mechanics of this algorithm and how to translate it into code.
* **Tolerance and pseudocount values**: To determine these values, there was a great amount of uncertainty. Tolerance for the Baum-Welch uses the same value as Forward-Backward. The pseudocount values were discussed during our live meetings. 

# Personal Reflections
## Group Leader
Group leader's reflection on the project

## Kailey 
Out of all of the algorithms we have learned this semester, this was truly the algorithm that had my head banging against the wall when trying to comprehend it. Each step had its own sub-steps which made it difficult for me to piece together and each resource had its own convention of naming the variables. Time was definitely a limitation when learning this algorithm. After reviewing the resources, the best-method for my understand was walking through the class example by hand on my own. 

The live sessions were used to code and conceptualize the algorithm. There were many times that we had to stop to comprehend how we wanted to approach the project and how to split the steps into various methods. Through perseverance we were able to construct a cohesive code that can produce an output. 

For future me, I would love to spend additional time learning this algorithm and being able to navigate different approaches to coding, how to efficiently train the model and how scale the data for the model to input larger sets of data. I would also love to compare our outputs to other HMM tools to view what parameters and outputs each tool has. 

# Generative AI Appendix
Anthropic. (Year). Claude [Large language model]. https://claude.ai

Kailey
*Use*: To comprehend the algorithm, such as determining tolerance values, how to plot using the module matplotlib and for formatting the MD file. 
*Justification*: The E and M step was the most confused for me. I asked Claude to break down the steps for me and how to approach organizing each step in the code. This was the first time using matplotlib that was not used as a driver code for us. I used Claude as an assistant in learning how to plot the graph and add the correct formatting. The mathematical equations and variables that use Greek letters were difficult to format, but AI provided responses in how to plot it and made me a cheat sheet for future reference. 

