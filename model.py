"""
Backpropagation (1986) from Scratch in NumPy

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - logistic
import numpy as np

def logistic(x):
    """
    Compute the logistic (sigmoid) function elementwise.

    The function maps any real-valued input to the range (0, 1).
    It supports scalars, lists, and NumPy arrays of any shape.

    A numerically stable implementation is used to avoid overflow
    warnings for very large positive or negative inputs.

    Parameters
    ----------
    x : scalar, list, or numpy.ndarray
        The total input to the logistic unit.

    Returns
    -------
    numpy.ndarray
        A float array with the same shape as the input.
        For a scalar input, returns a zero-dimensional array.
    """
    # Convert the input to a floating-point NumPy array.
    x = np.asarray(x, dtype=float)

    # Allocate the output array with the same shape.
    result = np.empty_like(x, dtype=float)

    # Separate non-negative and negative inputs to ensure numerical stability.
    positive = x >= 0

    # For non-negative inputs, use 1 / (1 + exp(-x)).
    result[positive] = 1.0 / (1.0 + np.exp(-x[positive]))

    # For negative inputs, use the mathematically equivalent stable form:
    # exp(x) / (1 + exp(x)).
    exp_x = np.exp(x[~positive])
    result[~positive] = exp_x / (1.0 + exp_x)

    return result

# Step 2 - init_net
def init_net(sizes, rng, scale=0.3):
    """
    Initialize a layered neural network with small random weights and biases.

    Parameters
    ----------
    sizes : list or tuple
        Number of units in each layer, starting from the input layer.
        Example: [6, 2, 1].

    rng : numpy.random.Generator
        Random number generator used to initialize the parameters.

    scale : float, default=0.3
        Upper and lower bounds for uniform random initialization.

    Returns
    -------
    list
        A list of (W, b) tuples, one for each pair of neighboring layers.
        W has shape (n_out, n_in), and b has shape (n_out,).
    """
    net = []

    # Initialize parameters for each pair of consecutive layers.
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):

        # Initialize weights first, with shape (n_out, n_in).
        W = rng.uniform(-scale, scale, (n_out, n_in))

        # Initialize biases next, with shape (n_out,).
        b = rng.uniform(-scale, scale, n_out)

        # Store the weights and biases for this layer.
        net.append((W, b))

    return net

# Step 3 - forward
def forward(net, inputs):
    """
    Perform forward propagation through a layered neural network.

    Each layer computes its weighted sum of inputs, adds its bias,
    and applies the logistic activation function.

    Parameters
    ----------
    net : list
        A list of (W, b) tuples representing the network layers.
        W has shape (n_out, n_in), and b has shape (n_out,).

    inputs : array-like
        Input data of shape (n_cases, n_in), with one input vector
        per row.

    Returns
    -------
    list
        Layer states starting from the input layer.
        Each state has shape (n_cases, n_units).
    """
    # Convert inputs to a floating-point NumPy array.
    states = [np.asarray(inputs, dtype=float)]

    # Process each layer sequentially.
    for W, b in net:

        # Calculate the weighted sum and add the layer biases.
        total_input = states[-1] @ W.T + b

        # Apply the logistic activation function.
        layer_output = logistic(total_input)

        # Store the activations of the current layer.
        states.append(layer_output)

    return states

# Step 4 - output_error
def output_error(y, d, margin=0.0):
    """
    Calculate the output error and its derivative with respect to
    the network's output activations.

    The error is half the sum of squared differences between
    actual and desired outputs, excluding units that fall within
    the specified margin of their binary target.

    Parameters
    ----------
    y : array-like
        Actual network outputs with shape (n_cases, n_out).

    d : array-like
        Desired binary outputs (0 or 1), with the same shape as y.

    margin : float, default=0.0
        Tolerance for considering an output sufficiently close
        to its desired binary target.

    Returns
    -------
    tuple
        E : float
            Half the sum of squared output errors.

        dE_dy : numpy.ndarray
            Derivative of the error with respect to each output,
            with the same shape as y.
    """
    # Convert actual and desired outputs to floating-point arrays.
    y = np.asarray(y, dtype=float)
    d = np.asarray(d, dtype=float)

    # Calculate the initial derivative of the error with respect
    # to each output: dE/dy = y - d.
    dE_dy = y - d

    # Identify outputs sufficiently close to their desired targets.
    # For target 1, an output must be strictly greater than 1 - margin.
    # For target 0, an output must be strictly less than margin.
    within_margin = (
        ((d == 1) & (y > 1.0 - margin)) |
        ((d == 0) & (y < margin))
    )

    # Ignore the error contribution of outputs within the margin.
    dE_dy = np.where(within_margin, 0.0, dE_dy)

    # Calculate half the sum of squared derivatives over all cases.
    E = float(0.5 * np.sum(dE_dy ** 2))

    return E, dE_dy

# Step 5 - backward
def backward(net, states, d, margin=0.0):
    """
    Perform backpropagation through the network.

    Calculate the derivatives of the error with respect to every
    weight and bias, accumulated over all training cases.

    Parameters
    ----------
    net : list
        A list of (W, b) tuples representing the network layers.

    states : list
        Layer activations returned by forward().
        Contains the input layer followed by every hidden and
        output layer.

    d : array-like
        Desired output values with shape (n_cases, n_out).

    margin : float, default=0.0
        Margin passed to output_error() when calculating the
        initial output error derivatives.

    Returns
    -------
    list
        A list of (dW, db) tuples, one per network layer,
        in the same order as net.

        dW has the same shape as W.
        db has the same shape as b.
    """
    # Start with the derivative of the error with respect
    # to the output layer activations.
    _, dE_dy = output_error(states[-1], d, margin)

    # Store gradients temporarily in reverse layer order.
    grads_reversed = []

    # Traverse the network from the output layer to the input layer.
    for layer_idx in range(len(net) - 1, -1, -1):

        # Retrieve the weights and bias of the current layer.
        W, b = net[layer_idx]

        # Activations of the layer below and the current layer.
        y_below = states[layer_idx]
        y = states[layer_idx + 1]

        # Calculate the derivative with respect to each unit's
        # total input using the logistic derivative.
        dE_dx = dE_dy * y * (1.0 - y)

        # Calculate the weight gradients, summed over all cases.
        dW = dE_dx.T @ y_below

        # Calculate the bias gradients, summed over all cases.
        db = np.sum(dE_dx, axis=0)

        # Store the gradients for the current layer.
        grads_reversed.append((dW, db))

        # Propagate the error derivative to the layer below.
        dE_dy = dE_dx @ W

    # Restore the original bottom-to-top network layer order.
    return grads_reversed[::-1]

# Step 6 - update_weights
def update_weights(net, grads, velocity, epsilon, alpha, decay=0.0, masks=None):
    """
    Update network weights and biases using gradient descent
    with an acceleration (momentum) term.

    The weight change is calculated as:

        delta_w(t) = -epsilon * gradient + alpha * delta_w(t-1)

    The new parameters are updated using:

        w = w + delta_w(t)

    Weight decay is applied after the parameter update.
    The stored velocity contains the parameter change before decay.

    Parameters
    ----------
    net : list
        Current network parameters as (W, b) tuples.

    grads : list
        Gradients as (dW, db) tuples, accumulated over all cases.

    velocity : list
        Previous weight changes as (vW, vb) tuples.
        Contains zeros before the first training sweep.

    epsilon : float
        Learning rate.

    alpha : float
        Acceleration (momentum) coefficient.

    decay : float, default=0.0
        Fraction by which weights and biases are reduced
        after each update.

    masks : list or None, default=None
        Optional list containing one entry per layer.
        Each entry is either None or a binary mask with
        the same shape as the layer's weight matrix.
        Masked connections do not receive weight updates.

    Returns
    -------
    tuple
        (new_net, new_velocity)

        new_net contains the updated (W, b) parameters.
        new_velocity contains the parameter changes before decay.
        The original input arrays remain unchanged.
    """
    new_net = []
    new_velocity = []

    # Process each layer independently.
    for layer_idx, ((W, b), (dW, db), (vW, vb)) in enumerate(
        zip(net, grads, velocity)
    ):

        # Calculate the weight change using gradient descent
        # and the previous weight change (momentum).
        delta_W = -epsilon * dW + alpha * vW

        # Calculate the bias change using the same update rule.
        delta_b = -epsilon * db + alpha * vb

        # Apply the optional connection mask to weight changes.
        # A zero mask prevents both the update and stored velocity.
        if masks is not None and masks[layer_idx] is not None:
            mask = np.asarray(masks[layer_idx], dtype=float)
            delta_W = delta_W * mask

        # Apply the calculated changes to the parameters.
        updated_W = W + delta_W
        updated_b = b + delta_b

        # Apply weight decay after the parameter updates.
        updated_W = (1.0 - decay) * updated_W
        updated_b = (1.0 - decay) * updated_b

        # Store the updated parameters.
        new_net.append((updated_W, updated_b))

        # Store the changes before weight decay.
        new_velocity.append((delta_W, delta_b))

    return new_net, new_velocity

# Step 7 - train
def train(net, inputs, targets, sweeps, epsilon, alpha,
          decay=0.0, margin=0.0, masks=None, velocity=None):
    """
    Train a layered neural network using the backpropagation
    learning procedure described in the 1986 paper.

    Gradients are accumulated over all training cases, and
    weights and biases are updated once per training sweep.

    Parameters
    ----------
    net : list
        Network parameters represented as (W, b) tuples.

    inputs : array-like
        Training inputs with shape (n_cases, n_in).

    targets : array-like
        Desired outputs with shape (n_cases, n_out).

    sweeps : int
        Number of complete training iterations.

    epsilon : float
        Learning rate used for gradient descent.

    alpha : float
        Acceleration (momentum) coefficient.

    decay : float, default=0.0
        Weight decay fraction applied after each update.

    margin : float, default=0.0
        Output error tolerance passed to output_error().

    masks : list or None, default=None
        Optional connection masks passed to update_weights().

    velocity : list or None, default=None
        Previous weight changes for momentum.
        If None, initializes all velocities to zero.

    Returns
    -------
    tuple
        (net, velocity, errors)

        net : Updated network parameters.
        velocity : Weight changes from the last sweep.
        errors : List of Python floats recording the error
                 before each sweep's weight update.
    """
    # Initialize velocity to zero for a fresh training session.
    # Each velocity array has the same shape as its corresponding
    # weight or bias array.
    if velocity is None:
        velocity = [
            (np.zeros_like(W), np.zeros_like(b))
            for W, b in net
        ]

    # Store the error recorded before each training sweep.
    errors = []

    # Perform the requested number of training sweeps.
    for _ in range(sweeps):

        # Step 1: Forward propagation through the entire network.
        states = forward(net, inputs)

        # Step 2: Calculate and record the current error
        # before changing the network parameters.
        E, _ = output_error(states[-1], targets, margin)
        errors.append(float(E))

        # Step 3: Calculate gradients for all weights and biases,
        # accumulated over all training cases.
        grads = backward(net, states, targets, margin)

        # Step 4: Update weights and biases once per sweep,
        # using gradient descent, momentum, decay, and masks.
        net, velocity = update_weights(
            net,
            grads,
            velocity,
            epsilon,
            alpha,
            decay,
            masks
        )

    return net, velocity, errors

# Step 8 - symmetry_data
def symmetry_data(n=6):
    """
    Generate all binary input patterns and their mirror-symmetry targets.

    Each input pattern is represented by its binary value, with the
    most significant bit appearing first.

    A pattern is considered symmetric if it is identical when reversed.

    Parameters
    ----------
    n : int, default=6
        Number of binary input units.

    Returns
    -------
    tuple
        X : numpy.ndarray
            All 2**n binary patterns, with shape (2**n, n).

        D : numpy.ndarray
            Target values with shape (2**n, 1).
            A value of 1 indicates mirror symmetry; otherwise 0.
    """
    # Generate integers representing all possible binary patterns.
    numbers = np.arange(2**n)

    # Define bit positions from the most significant bit to the least.
    bit_positions = np.arange(n - 1, -1, -1)

    # Convert each integer into an n-bit binary vector.
    X = ((numbers[:, None] >> bit_positions) & 1).astype(float)

    # Identify patterns that remain unchanged when reversed.
    symmetric = np.all(X == X[:, ::-1], axis=1)

    # Convert Boolean symmetry indicators into float targets.
    D = symmetric.astype(float).reshape(-1, 1)

    return X, D

# Step 9 - sweeps_to_learn
def sweeps_to_learn(net, inputs, targets, epsilon, alpha, max_sweeps):
    """
    Train the network until every output is within 0.2 of its target.

    Training is performed one sweep at a time, preserving the
    momentum velocity between consecutive sweeps.

    Parameters
    ----------
    net : list
        Initial network parameters represented as (W, b) tuples.

    inputs : array-like
        Input patterns with shape (n_cases, n_in).

    targets : array-like
        Desired outputs with shape (n_cases, n_out).

    epsilon : float
        Learning rate used for gradient descent.

    alpha : float
        Acceleration (momentum) coefficient.

    max_sweeps : int
        Maximum number of training sweeps.

    Returns
    -------
    tuple
        (t, net)

        t : int or None
            Number of sweeps required to learn the task.
            Returns None if the task is not learned within
            max_sweeps.

        net : list
            Network parameters at the point of learning,
            or after max_sweeps if learning was unsuccessful.
    """
    # Start with no previous velocity.
    # The train() function initializes it to zeros.
    velocity = None

    # Train the network one sweep at a time.
    for t in range(1, max_sweeps + 1):

        # Perform exactly one training sweep while carrying
        # forward the velocity from the previous sweep.
        net, velocity, _ = train(
            net,
            inputs,
            targets,
            sweeps=1,
            epsilon=epsilon,
            alpha=alpha,
            decay=0.0,
            margin=0.0,
            masks=None,
            velocity=velocity
        )

        # Evaluate the updated network using a margin of 0.2.
        y = forward(net, inputs)[-1]

        # Check whether every output is sufficiently close
        # to its corresponding binary target.
        E, _ = output_error(y, targets, margin=0.2)

        # Return immediately when the entire task is learned.
        if E == 0.0:
            return t, net

    # Return None if the network did not learn within the limit.
    return None, net

# Step 10 - mirror_pattern
def mirror_pattern(W):
    """
    Measure how closely a two-hidden-unit network's input weights
    match the mirror-symmetry solution described in the 1986 paper.

    Parameters
    ----------
    W : array-like
        Input-to-hidden weight matrix with shape (2, n),
        where n is an even number of input units.

    Returns
    -------
    dict
        A dictionary containing four measurements:

        mirror : list of float
            For each hidden unit, the maximum absolute sum of
            mirror-image weights divided by its largest absolute
            weight.

        ratios : list of list of float
            Sorted absolute first-half weights, normalized by
            the smallest absolute first-half weight.

        opposite : float
            Maximum absolute sum of corresponding weights from
            the two hidden units, divided by the largest
            absolute weight in the entire matrix.

        min_gap : list of float
            For each hidden unit, the smallest difference between
            two subset sums of its first-half weights.
    """
    # Convert the weight matrix into a floating-point NumPy array.
    W = np.asarray(W, dtype=float)

    # Validate the required weight matrix structure.
    if W.ndim != 2 or W.shape[0] != 2 or W.shape[1] % 2 != 0:
        raise ValueError("W must have shape (2, n), where n is even.")

    n = W.shape[1]
    half = n // 2

    # Store measurements for each hidden unit.
    mirror = []
    ratios = []
    min_gap = []

    # Find the largest absolute weight in the entire matrix.
    global_max = np.max(np.abs(W)) if W.size else 0.0

    # Generate all possible subsets of the first-half inputs.
    subset_indices = np.arange(2**half)
    bit_positions = np.arange(half)

    subset_masks = (
        (subset_indices[:, None] >> bit_positions) & 1
    ).astype(float)

    # Analyze each hidden unit independently.
    for row in W:

        # Extract the first-half input weights.
        first_half = row[:half]

        # Extract mirror-image weights in reverse order.
        second_half = row[half:][::-1]

        # --------------------------------------------------
        # 1. Measure mirror-image weight symmetry.
        # --------------------------------------------------
        numerator = (
            np.max(np.abs(first_half + second_half))
            if half > 0 else 0.0
        )

        denominator = np.max(np.abs(row)) if n > 0 else 0.0

        mirror_score = (
            numerator / denominator
            if denominator > 0 else 0.0
        )

        mirror.append(float(mirror_score))

        # --------------------------------------------------
        # 2. Calculate normalized first-half weight ratios.
        # --------------------------------------------------
        magnitudes = np.sort(np.abs(first_half))

        if half > 0:
            smallest = magnitudes[0]

            # Handle zero minimum weights without runtime warnings.
            with np.errstate(divide="ignore", invalid="ignore"):
                normalized_ratios = magnitudes / smallest

            ratios.append([
                float(value) for value in normalized_ratios
            ])
        else:
            ratios.append([])

        # --------------------------------------------------
        # 3. Calculate every possible subset sum.
        # --------------------------------------------------
        subset_sums = subset_masks @ first_half

        # Sort the subset sums to find the smallest difference
        # between any two distinct subset combinations.
        sorted_sums = np.sort(subset_sums)

        if len(sorted_sums) > 1:
            gaps = np.diff(sorted_sums)
            smallest_gap = np.min(gaps)
        else:
            smallest_gap = 0.0

        min_gap.append(float(smallest_gap))

    # --------------------------------------------------
    # 4. Measure whether the two hidden units have
    #    corresponding weights with opposite signs.
    # --------------------------------------------------
    opposite_numerator = (
        np.max(np.abs(W[0] + W[1]))
        if n > 0 else 0.0
    )

    opposite = (
        opposite_numerator / global_max
        if global_max > 0 else 0.0
    )

    return {
        "mirror": mirror,
        "ratios": ratios,
        "opposite": float(opposite),
        "min_gap": min_gap
    }

# Step 11 - family_cases
def family_cases():
    """
    Generate training cases for the English and Italian family trees.

    Each case represents a (person, relationship) question.
    The target identifies every person who satisfies that
    relationship.

    Parameters
    ----------
    None

    Returns
    -------
    tuple
        cases : list of tuple
            Valid (person, relationship) pairs, ordered by
            PEOPLE first and RELATIONSHIPS second.

        X : numpy.ndarray
            Input matrix with shape (len(cases), 36).
            The first 24 columns represent people, and the
            remaining 12 columns represent relationships.

        D : numpy.ndarray
            Target matrix with shape (len(cases), 24).
            Each row contains a 1 for every valid answer.
    """
    # Create lookup dictionaries for efficient one-hot encoding.
    people_index = {person: i for i, person in enumerate(PEOPLE)}
    relationship_index = {
        relationship: i
        for i, relationship in enumerate(RELATIONSHIPS)
    }

    male_people = set(MALE)

    # Identify relationships whose answers must be male.
    male_relationships = {
        "father", "husband", "son",
        "brother", "uncle", "nephew"
    }

    # Build parent, child, and sibling relationships.
    parents_of = {person: set() for person in PEOPLE}
    children_of = {person: set() for person in PEOPLE}
    siblings_of = {person: set() for person in PEOPLE}

    for (father, mother), children in CHILDREN.items():

        # Record the children of each parent.
        children_of[father].update(children)
        children_of[mother].update(children)

        # Record both parents of every child.
        for child in children:
            parents_of[child].update((father, mother))

            # Every other child of the same parents is a sibling.
            siblings_of[child].update(
                other for other in children if other != child
            )

    # Build the spouse lookup in both directions.
    spouses = {}

    for husband, wife in COUPLES:
        spouses[husband] = wife
        spouses[wife] = husband

    # Identify the uncles and aunts of every person.
    uncle_aunts_of = {person: set() for person in PEOPLE}

    for person in PEOPLE:

        for parent in parents_of[person]:

            # A parent's siblings are the person's uncles and aunts.
            for sibling in siblings_of[parent]:
                uncle_aunts_of[person].add(sibling)

                # The spouse of a parent's sibling is also an
                # uncle or aunt by marriage.
                spouse = spouses.get(sibling)

                if spouse is not None:
                    uncle_aunts_of[person].add(spouse)

    # Generate all valid questions and their answers.
    cases = []
    answers_by_case = {}

    for person in PEOPLE:

        # Find every person who is a nephew or niece of this person.
        nephews_nieces = {
            relative
            for relative in PEOPLE
            if person in uncle_aunts_of[relative]
        }

        # Build the possible answers for each relationship.
        candidates = {
            "father": parents_of[person],
            "mother": parents_of[person],
            "husband": {spouses[person]} if person in spouses else set(),
            "wife": {spouses[person]} if person in spouses else set(),
            "son": children_of[person],
            "daughter": children_of[person],
            "brother": siblings_of[person],
            "sister": siblings_of[person],
            "uncle": uncle_aunts_of[person],
            "aunt": uncle_aunts_of[person],
            "nephew": nephews_nieces,
            "niece": nephews_nieces
        }

        for relationship in RELATIONSHIPS:

            possible_answers = candidates[relationship]

            # Filter answers according to the required sex.
            # Male relationships require q in MALE.
            # All other relationships require q not in MALE.
            answers = [
                q for q in PEOPLE
                if q in possible_answers
                and (
                    (relationship in male_relationships)
                    == (q in male_people)
                )
            ]

            # Keep only questions that have at least one answer.
            if answers:
                case = (person, relationship)
                cases.append(case)
                answers_by_case[case] = answers

    # Allocate the input and target matrices.
    X = np.zeros(
        (len(cases), len(PEOPLE) + len(RELATIONSHIPS)),
        dtype=float
    )

    D = np.zeros(
        (len(cases), len(PEOPLE)),
        dtype=float
    )

    # Encode each question and all its correct answers.
    for k, (person, relationship) in enumerate(cases):

        # One-hot encoding for the person.
        X[k, people_index[person]] = 1.0

        # One-hot encoding for the relationship.
        X[k, len(PEOPLE) + relationship_index[relationship]] = 1.0

        # Multi-hot encoding for every correct answer.
        for answer in answers_by_case[(person, relationship)]:
            D[k, people_index[answer]] = 1.0

    return cases, X, D

# Step 12 - family_net
def family_net(rng, scale=1.0):
    """
    Build the five-layer neural network for the family-tree experiment.

    The network architecture is:
        36 -> 12 -> 12 -> 6 -> 24

    The first hidden layer contains two separate groups:
        - Units 0 to 5 receive connections only from person inputs.
        - Units 6 to 11 receive connections only from relationship inputs.

    All subsequent layers are fully connected.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random number generator used to initialize the network.

    scale : float, default=1.0
        Range parameter for uniform random weight and bias initialization.

    Returns
    -------
    tuple
        net : list
            Network parameters as (W, b) tuples for each layer.

        masks : list
            Four entries, one per layer.
            The first entry is a binary connection mask of shape (12, 36).
            The remaining three entries are None.
    """
    # Initialize all four layers using the existing initialization function.
    # The architecture consists of 36 inputs, followed by 12, 12, 6,
    # and 24 units in successive layers.
    net = init_net([36, 12, 12, 6, 24], rng, scale=scale)

    # Retrieve the weights of the first hidden layer.
    W, b = net[0]

    # Create a mask where 1 indicates an existing connection
    # and 0 indicates a missing connection.
    mask = np.ones_like(W)

    # Units 0 to 5 connect only to the 24 person inputs.
    # Remove their connections to the 12 relationship inputs.
    W[:6, 24:] = 0.0
    mask[:6, 24:] = 0.0

    # Units 6 to 11 connect only to the 12 relationship inputs.
    # Remove their connections to the 24 person inputs.
    W[6:, :24] = 0.0
    mask[6:, :24] = 0.0

    # Store the modified first-layer weights.
    net[0] = (W, b)

    # Only the first layer requires a connection mask.
    # All subsequent layers remain fully connected.
    masks = [mask, None, None, None]

    return net, masks

# Step 13 - train_family_trees
def train_family_trees(X, D, rng, sweeps=1500, epsilon=0.05,
                       decay=0.0005, scale=1.0):
    """
    Train the family-tree network using the two-stage learning
    schedule described in the 1986 paper.

    Stage 1:
        20 sweeps with epsilon=0.005 and alpha=0.5.

    Stage 2:
        Remaining sweeps with the specified epsilon and alpha=0.9.

    Both stages use margin=0.2, the specified weight decay,
    and the connection masks from family_net().

    Momentum velocity is carried forward between both stages.

    Parameters
    ----------
    X : array-like
        Training inputs with shape (n_cases, 36).

    D : array-like
        Desired outputs with shape (n_cases, 24).

    rng : numpy.random.Generator
        Random number generator used to initialize the network.

    sweeps : int, default=1500
        Total number of training sweeps.

    epsilon : float, default=0.05
        Learning rate for the second training stage.

    decay : float, default=0.0005
        Weight decay applied during both training stages.

    scale : float, default=1.0
        Weight initialization scale passed to family_net().

    Returns
    -------
    tuple
        (net, errors)

        net : list
            Trained network parameters.

        errors : list
            Error values recorded across all training sweeps,
            with the first-stage errors followed by second-stage
            errors.
    """
    # Step 1: Build the five-layer family-tree network
    # and retrieve its connection masks.
    net, masks = family_net(rng, scale=scale)

    # Determine the number of sweeps in each training stage.
    first_sweeps = min(20, sweeps)
    remaining_sweeps = max(0, sweeps - 20)

    # Step 2: First training stage.
    # Use a smaller learning rate and momentum coefficient.
    net, velocity, errors_first = train(
        net,
        X,
        D,
        sweeps=first_sweeps,
        epsilon=0.005,
        alpha=0.5,
        decay=decay,
        margin=0.2,
        masks=masks
    )

    # Step 3: Second training stage.
    # Continue training with the returned velocity from stage 1.
    net, velocity, errors_second = train(
        net,
        X,
        D,
        sweeps=remaining_sweeps,
        epsilon=epsilon,
        alpha=0.9,
        decay=decay,
        margin=0.2,
        masks=masks,
        velocity=velocity
    )

    # Step 4: Combine errors from both training stages.
    errors = errors_first + errors_second

    return net, errors

# Step 14 - feature_scores
def feature_scores(W, labels):
    """
    Measure how strongly each hidden unit's incoming weights
    correlate with a given feature of the people.

    The score is the absolute Pearson correlation between
    each row of W and the labels.

    Parameters
    ----------
    W : array-like
        Weight matrix with shape (n_units, n_people).
        Each row contains the incoming weights of one hidden unit.

    labels : array-like
        Numerical feature labels with length n_people.
        Examples include nationality or generation.

    Returns
    -------
    numpy.ndarray
        Float array of shape (n_units,).
        Each score is between 0 and 1.

        A score of 1 indicates perfect positive or negative
        correlation, while 0 indicates no linear correlation.

        Returns 0 for constant weight rows or constant labels.
    """
    # Convert inputs to floating-point NumPy arrays.
    W = np.asarray(W, dtype=float)
    labels = np.asarray(labels, dtype=float)

    # Validate the dimensions and compatibility of the inputs.
    if W.ndim != 2:
        raise ValueError("W must be a 2-dimensional array.")

    if labels.ndim != 1 or labels.shape[0] != W.shape[1]:
        raise ValueError(
            "labels must be a 1-dimensional array with length n_people."
        )

    # Return zero scores if there are no people.
    if W.shape[1] == 0:
        return np.zeros(W.shape[0], dtype=float)

    # Center each hidden unit's incoming weights around its mean.
    W_centered = W - np.mean(W, axis=1, keepdims=True)

    # Center the feature labels around their mean.
    labels_centered = labels - np.mean(labels)

    # Calculate the numerator of the Pearson correlation.
    numerator = np.sum(
        W_centered * labels_centered[None, :],
        axis=1
    )

    # Calculate the denominator of the Pearson correlation.
    W_spread = np.sum(W_centered ** 2, axis=1)
    labels_spread = np.sum(labels_centered ** 2)

    denominator = np.sqrt(W_spread * labels_spread)

    # Calculate the absolute correlation.
    # Constant rows or constant labels receive a score of zero.
    scores = np.divide(
        np.abs(numerator),
        denominator,
        out=np.zeros_like(numerator, dtype=float),
        where=denominator > 0
    )

    # Protect against tiny floating-point deviations above 1.
    return np.clip(scores, 0.0, 1.0)

