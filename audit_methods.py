"""
audit_methods.py — every method used in the student paper, written to be read.

Used by the notebooks 02-05 of the reproduction series. Everything here is a readable rewrite
of the code in the original experiment notebooks (exp7-exp11). The arithmetic is kept in the
same order as the original, so the results are identical number for number.

Notation used throughout (the same as in the paper)
---------------------------------------------------
R      number of repetitions (simulated audits); arrays are shaped (R, ...)
C      number of cells (8 in the paper)
G      number of audited groups (20 or 26)
N_c    population size of each cell, shape (C,)
n_c    number of labelled people in each cell, shape (C,)
xb     sampled positives per cell and repetition, shape (R, C)
xa     sampled accepted positives (true positives) per cell and repetition, shape (R, C)
Mg     group-membership matrix, shape (G, C): Mg[g, c] = 1 if cell c belongs to group g
a_side error allowed in ONE tail of the interval, e.g. 0.025 for a 95% interval,
       or alpha / (2 G) for Bonferroni

Every interval function returns two arrays (L, U) of shape (R, G):
the lower and upper end of the interval for D_g = TPR_g - TPR_reference of every group.
A group without enough information gets the uninformative interval [-1, 1].
"""

# HOW THIS FILE IS ORGANISED
#   1. Groups and cells            -> which cells make up which group
#   2. Allocation and sampling     -> how many people are labelled per cell, and the simulated audits
#   3. Score intervals             -> Newcombe (NC), Agresti-Caffo (AC), Miettinen-Nurminen (MN),
#                                     each optionally with the finite-population correction (FPC)
#   4. Wald-type intervals         -> naive Wald, Delta, Fieller
#   5. M8                          -> the purpose-built null-restricted interval
#   6. Simulation-based intervals  -> rescaling bootstrap and Bayesian
#   7. Decisions and evaluation    -> fair / violating / unresolved, and all scores of a method

import itertools                  # to build all combinations of attribute values

import numpy as np                # arrays and vectorised arithmetic
from scipy import stats           # normal and Student-t quantiles (critical values such as 1.96)


# =====================================================================================
# 1. Groups and cells
# =====================================================================================

def all_groups_of_three_attributes(attribute_values):
    """All groups defined by 1, 2 or 3 attributes (26 groups for 3 binary attributes).

    attribute_values: dict  attribute name -> list of its values (in a fixed order).
    Returns (cells, groups):
      cells  = list of value combinations, one per cell (8 cells)
      groups = list of (name, {attribute: value}) in the paper's order:
               first the groups with 1 attribute, then 2, then 3.
    """
    # A cell fixes a value for EVERY attribute, e.g. ("Female", "White", "Young").
    # itertools.product lists all 2 x 2 x 2 = 8 such combinations.
    cells = list(itertools.product(*attribute_values.values()))
    # Now collect the groups. A group fixes a value for only SOME attributes.
    groups = []
    # depth = how many attributes define the group (1: "Female"; 2: "Female & White"; 3: a single cell)
    for depth in (1, 2, 3):
        # choose which attributes are used, e.g. ("sex",) or ("sex", "race_binary")
        for chosen_attributes in itertools.combinations(attribute_values, depth):
            # the possible values of each chosen attribute
            value_lists = [attribute_values[a] for a in chosen_attributes]
            # every combination of those values gives one group
            for values in itertools.product(*value_lists):
                # readable name, e.g. "Female & Non-White"
                name = " & ".join(str(v) for v in values)
                # the definition, e.g. {"sex": "Female", "race_binary": "Non-White"}
                definition = dict(zip(chosen_attributes, values))
                groups.append((name, definition))
    # 6 groups of depth 1 + 12 of depth 2 + 8 of depth 3 = 26 groups
    return cells, groups


def membership_matrix(cells, groups, attribute_names):
    """Mg[g, c] = 1.0 if cell c has all the attribute values that define group g."""
    rows = []
    # one row per group
    for _, definition in groups:
        row = []
        # one column per cell
        for cell in cells:
            # the cell belongs to the group if it agrees with EVERY attribute value of the group
            cell_belongs = all(cell[attribute_names.index(a)] == v for a, v in definition.items())
            row.append(float(cell_belongs))   # 1.0 = belongs, 0.0 = does not
        rows.append(row)
    # shape (G, C). Multiplying cell counts by Mg.T adds up the cells of each group.
    return np.array(rows)


# =====================================================================================
# 2. Allocating labels to cells, and drawing audit samples
# =====================================================================================

def allocate(N_c, budget, design):
    """Number of labels per cell for a total budget.

    Proportional: each cell gets labels in proportion to its size (largest remainders
                  are rounded up so that the total is exactly the budget).
    EqualCell:    every cell gets the same number of labels; a cell that is used up
                  (fully labelled) drops out and its share goes to the other cells.
    Every cell gets at least 2 labels.
    """
    number_of_cells = len(N_c)
    if design == "Proportional":
        # ideal (fractional) number of labels: the cell's share of the population times the budget
        exact_share = N_c * budget / N_c.sum()
        # round everything down first ...
        labels = np.floor(exact_share).astype(int)
        # ... remember how much each cell lost by rounding down ...
        remainders = exact_share - labels
        # ... and how many labels are still unassigned because of that
        missing = budget - labels.sum()
        # give one extra label to the cells that lost the most by rounding
        cells_with_largest_remainder = np.argsort(-remainders)[:missing]
        labels[cells_with_largest_remainder] += 1
    else:  # EqualCell
        labels = np.zeros(number_of_cells, int)          # start with no labels anywhere
        labels_left = budget                             # labels still to hand out
        cell_is_open = np.ones(number_of_cells, bool)    # a cell is "open" until everyone in it is labelled
        # keep handing out labels in rounds until the budget is used up
        while labels_left > 0:
            open_cells = cell_is_open.sum()
            # equal share for every open cell in this round
            if labels_left >= open_cells:
                share = labels_left // open_cells
            else:
                share = 0
            if share == 0:
                # fewer labels left than open cells: give one each to the first open cells
                for c in np.where(cell_is_open)[0][:labels_left]:
                    labels[c] += 1
                break
            # a cell cannot get more labels than it still has unlabelled people
            room_left = N_c.astype(int) - labels
            add = np.minimum(share, room_left)
            add[~cell_is_open] = 0                       # closed cells get nothing
            labels = labels + add
            labels_left -= add.sum()                     # whatever a full cell could not take is handed out next round
            cell_is_open = labels < N_c                  # close cells that are now fully labelled
    # every cell needs at least 2 labels (variances use n_c - 1 in the denominator)
    labels = np.maximum(labels, 2)
    return labels.astype(float)


def draw_audit_samples(rng, A_c, B_c, N_c, n_c, repetitions):
    """Stratified sampling WITHOUT replacement, independently in every cell.

    A cell has three kinds of people: true positives (A_c), false negatives (B_c - A_c)
    and negatives (N_c - B_c). Drawing n_c people without replacement gives the counts of
    each kind from a multivariate hypergeometric distribution.
    Returns xa (sampled true positives) and xb (sampled positives), shape (repetitions, C).
    """
    number_of_cells = len(N_c)
    # empty tables to fill: one row per simulated audit, one column per cell
    xa = np.empty((repetitions, number_of_cells))
    xb = np.empty((repetitions, number_of_cells))
    # every cell is sampled on its own (stratified sampling)
    for c in range(number_of_cells):
        # the three kinds of people in this cell
        true_positives = A_c[c]                          # positive and accepted by the classifier
        false_negatives = B_c[c] - A_c[c]                # positive but rejected
        negatives = int(N_c[c]) - B_c[c]                 # not positive (do not enter the TPR)
        # draw n_c people without replacement, `repetitions` times;
        # counts[r] = (TPs drawn, FNs drawn, negatives drawn) in audit r
        counts = rng.multivariate_hypergeometric([true_positives, false_negatives, negatives],
                                                 int(n_c[c]), size=repetitions)
        xa[:, c] = counts[:, 0]                          # sampled accepted positives (numerator of the TPR)
        xb[:, c] = counts[:, 0] + counts[:, 1]           # sampled positives (denominator of the TPR)
    return xa, xb


# =====================================================================================
# 3. The two-sample building blocks: group versus complement
# =====================================================================================
#
# D_g = TPR_g - TPR_reference = (1 - rho_g) * (TPR_g - TPR_complement),
# where rho_g is the group's share of all positives. Group and complement consist of
# different cells, so their estimates are independent and two-sample methods apply.

def group_and_complement(xa, xb, n_c, N_c, Mg, min_pos, fpc=False):
    """Weighted TPR estimates of every group and its complement, their Kish effective
    sample sizes, rho = B_g / B_r, and the minimum-information gate.

    fpc=True multiplies every cell's term in the effective-size denominator by the
    finite-population correction 1 - n_c / N_c (the paper's NC-FPC idea).
    """
    weight = N_c / n_c                                   # each labelled person stands for w_c people

    # estimated totals of accepted positives (A) and positives (B)
    A_group = (weight * xa) @ Mg.T                       # add up the weighted cells of each group, (R, G)
    B_group = (weight * xb) @ Mg.T
    A_reference = (weight * xa).sum(-1)[:, None]         # totals for everyone (all cells), (R, 1)
    B_reference = (weight * xb).sum(-1)[:, None]
    A_complement = A_reference - A_group                 # everyone outside the group
    B_complement = B_reference - B_group

    # Kish effective sample size: (sum of weights)^2 / (sum of squared weights),
    # summed over the sampled positives of the group (or of the complement)
    squared_weight_terms = weight ** 2 * xb              # per cell: (weight^2) x (number of sampled positives)
    if fpc:
        unlabelled_share = 1 - n_c / N_c                 # finite-population correction per cell
        # a cell that is mostly labelled contributes little uncertainty -> larger effective size
        squared_weight_terms = weight ** 2 * xb * unlabelled_share
    # numerator: (sum of weights)^2 = B^2; denominator: summed over the group's (or complement's) cells.
    # np.maximum(..., 1e-300) only prevents division by zero.
    n_eff_group = B_group ** 2 / np.maximum(squared_weight_terms @ Mg.T, 1e-300)
    n_eff_complement = B_complement ** 2 / np.maximum(squared_weight_terms @ (1 - Mg).T, 1e-300)

    # weighted TPR estimates (0/0 gives NaN for empty groups; the warnings are silenced)
    with np.errstate(invalid="ignore", divide="ignore"):
        tpr_group = A_group / B_group
        tpr_complement = A_complement / B_complement
    # the group's share of all positives; used later to turn TPR_g - TPR_complement into D_g
    rho = B_group / B_reference

    # minimum-information rule: at least `min_pos` sampled positives in the group (and overall)
    sampled_positives_in_group = xb @ Mg.T
    gate = ((sampled_positives_in_group >= min_pos) & (xb.sum(-1)[:, None] >= min_pos)
            & (B_group > 0) & (B_complement > 0))       # True = enough data to compute a real interval
    return tpr_group, tpr_complement, n_eff_group, n_eff_complement, rho, gate


def wilson(p, n, z):
    """Wilson score interval for one proportion p with (effective) sample size n."""
    # the Wilson formula: centre pulled slightly towards 1/2, half-width from the score test
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    spread = np.clip(p * (1 - p) / n + z * z / (4 * n * n), 0, None)   # clip guards against tiny negatives
    half_width = z * np.sqrt(spread) / denominator
    return centre - half_width, centre + half_width


def _scale_to_disparity(lower, upper, rho, gate):
    """Multiply an interval for TPR_g - TPR_complement by (1 - rho) to get one for D_g.
    Groups that fail the minimum-information rule get [-1, 1]."""
    scale = 1 - rho                                      # D_g = (1 - rho) * (TPR_g - TPR_complement)
    # where the gate is open: scaled interval, kept inside [-1, 1]; otherwise the "no information" interval
    L = np.where(gate, np.clip(scale * lower, -1, 1), -1.0)
    U = np.where(gate, np.clip(scale * upper, -1, 1), 1.0)
    return L, U


def newcombe(xa, xb, n_c, N_c, Mg, a_side, min_pos=10, fpc=False):
    """Newcombe's hybrid score interval (MOVER-Wilson); fpc=True gives NC-FPC."""
    # estimates, effective sizes, rho and the gate for every group and its complement
    tpr_g, tpr_c, n_g, n_c_eff, rho, gate = group_and_complement(xa, xb, n_c, N_c, Mg, min_pos, fpc)
    z = stats.norm.ppf(1 - a_side)                       # critical value (1.96 for 95%; larger with Bonferroni)
    with np.errstate(invalid="ignore"):
        # one Wilson interval for the group and one for the complement
        lower_g, upper_g = wilson(tpr_g, n_g, z)
        lower_c, upper_c = wilson(tpr_c, n_c_eff, z)
        difference = tpr_g - tpr_c                       # estimated TPR_g - TPR_complement
        # lowest plausible difference: group lower AND complement higher (and vice versa)
        # the two distances are combined like independent errors: square root of the sum of squares
        lower = difference - np.sqrt((tpr_g - lower_g) ** 2 + (upper_c - tpr_c) ** 2)
        upper = difference + np.sqrt((upper_g - tpr_g) ** 2 + (tpr_c - lower_c) ** 2)
    # convert to an interval for D_g and apply the minimum-information rule
    return _scale_to_disparity(lower, upper, rho, gate)


def agresti_caffo(xa, xb, n_c, N_c, Mg, a_side, min_pos=10, fpc=False):
    """Agresti-Caffo: add one success and one failure to each side, then Wald; fpc=True gives AC-FPC."""
    tpr_g, tpr_c, n_g, n_c_eff, rho, gate = group_and_complement(xa, xb, n_c, N_c, Mg, min_pos, fpc)
    z = stats.norm.ppf(1 - a_side)
    with np.errstate(invalid="ignore"):
        # adjusted rates: (successes + 1) / (size + 2), which pulls extreme rates away from 0 and 1
        adjusted_g = (n_g * tpr_g + 1) / (n_g + 2)
        adjusted_c = (n_c_eff * tpr_c + 1) / (n_c_eff + 2)
        # ordinary two-sample Wald standard error, computed with the adjusted rates and sizes
        standard_error = np.sqrt(adjusted_g * (1 - adjusted_g) / (n_g + 2)
                                 + adjusted_c * (1 - adjusted_c) / (n_c_eff + 2))
        difference = adjusted_g - adjusted_c
    # estimate +- z standard errors, converted to an interval for D_g
    return _scale_to_disparity(difference - z * standard_error, difference + z * standard_error, rho, gate)


# ---------------- Miettinen-Nurminen -----------------------------------------------

def _mn_best_fitting_pair(p1, p2, n1, n2, delta):
    """Restricted maximum-likelihood TPRs (p1~, p2~) under the constraint p1 - p2 = delta.
    Closed-form solution of a cubic equation (Miettinen & Nurminen 1985; Farrington & Manning 1990)."""
    # coefficients a, b, c, d of the cubic equation whose root is the best-fitting p1~
    ratio = n2 / n1
    a = 1 + ratio
    b = -(1 + ratio + p1 + ratio * p2 + delta * (ratio + 2))
    c = delta ** 2 + delta * (2 * p1 + ratio + 1) + p1 + ratio * p2
    d = -p1 * delta * (1 + delta)
    # trigonometric (closed-form) solution of the cubic, as given by Farrington & Manning
    v = b ** 3 / (3 * a) ** 3 - b * c / (6 * a ** 2) + d / (2 * a)
    u = np.sign(v) * np.sqrt(np.clip(b ** 2 / (3 * a) ** 2 - c / (3 * a), 0, None))
    u = np.where(u == 0, 1e-300, u)                      # avoid dividing by zero
    angle = (np.pi + np.arccos(np.clip(v / u ** 3, -1, 1))) / 3
    best_p1 = np.clip(2 * u * np.cos(angle) - b / (3 * a), 0, 1)
    best_p2 = np.clip(best_p1 - delta, 0, 1)             # the pair must differ by exactly delta
    return best_p1, best_p2


def mn_score(p1, p2, n1, n2, delta):
    """Distance between the observed difference and the candidate delta, in standard errors
    computed at the best-fitting pair (times the correction N / (N - 1))."""
    best_p1, best_p2 = _mn_best_fitting_pair(p1, p2, n1, n2, delta)
    # variance of the observed difference IF the true difference were delta,
    # times the small-sample correction (n1 + n2) / (n1 + n2 - 1)
    variance = (best_p1 * (1 - best_p1) / n1 + best_p2 * (1 - best_p2) / n2) * (n1 + n2) / (n1 + n2 - 1)
    # how many standard errors the observed difference lies from delta (signed)
    return (p1 - p2 - delta) / np.sqrt(np.maximum(variance, 1e-300))


def mn_interval_for_difference(p1, p2, n1, n2, z, n_bisect):
    """End points of the MN interval for p1 - p2, found by bisection.

    The score decreases as delta grows. The lower end solves score(delta) = +z on (-1, d0],
    the upper end solves score(delta) = -z on [d0, 1). Both are bisected at the same time:
    index 0 of the stacked arrays is the lower end, index 1 the upper end.
    """
    d0 = p1 - p2                                         # the observed difference (score = 0 here)
    shape = np.shape(p1)
    # the score values that mark the two ends: +z (lower end) and -z (upper end)
    target = np.stack([np.broadcast_to(z, shape), -np.broadcast_to(z, shape)])
    # search brackets: lower end lies in (-1, d0], upper end in [d0, 1)
    low = np.stack([np.broadcast_to(-1 + 1e-12, shape), np.broadcast_to(d0, shape)]).copy()
    high = np.stack([np.broadcast_to(d0, shape), np.broadcast_to(1 - 1e-12, shape)]).copy()
    # bisection: halve each bracket n_bisect times
    for _ in range(n_bisect):
        middle = (low + high) / 2
        score = mn_score(p1, p2, n1, n2, middle)
        # score still above the target -> the end point lies further to the right
        root_is_to_the_right = score > target
        low = np.where(root_is_to_the_right, middle, low)
        high = np.where(root_is_to_the_right, high, middle)
    root = (low + high) / 2                              # middle of the final (tiny) bracket
    return root[0], root[1]                              # lower end, upper end


def miettinen_nurminen(xa, xb, n_c, N_c, Mg, a_side, fpc=False, min_pos_list=(10, 1), n_bisect=22):
    """Miettinen-Nurminen score interval for every group; fpc=True gives MN-FPC.
    Returns {min_pos: (L, U)}: the interval with each minimum-information rule in min_pos_list."""
    # estimates and effective sizes (min_pos=0: the gate is applied separately below)
    tpr_g, tpr_c, n_g, n_c_eff, rho, _ = group_and_complement(xa, xb, n_c, N_c, Mg, 0, fpc)
    # replace NaNs (empty groups) by harmless numbers; those groups are closed by the gate anyway
    p1 = np.nan_to_num(tpr_g)
    p2 = np.nan_to_num(tpr_c)
    n1 = np.maximum(np.nan_to_num(n_g), 1e-9)
    n2 = np.maximum(np.nan_to_num(n_c_eff), 1e-9)
    z = stats.norm.ppf(1 - a_side)
    # the expensive part (bisection) is done only once ...
    lower, upper = mn_interval_for_difference(p1, p2, n1, n2, z, n_bisect)
    out = {}
    # ... and then combined with each minimum-information rule
    for min_pos in min_pos_list:
        gate = group_and_complement(xa, xb, n_c, N_c, Mg, min_pos, fpc)[5]   # [5] = the gate
        out[min_pos] = _scale_to_disparity(lower, upper, rho, gate)
    return out


# =====================================================================================
# 4. Wald-type intervals: naive Wald, Delta and Fieller
# =====================================================================================

def cell_covariances(xa, xb, n_c, N_c):
    """Estimated variances and covariance of each cell's estimated totals (A_c, B_c)
    under sampling without replacement (including the finite-population correction)."""
    # sample variances/covariance of the 0/1 indicators "accepted positive" (a) and "positive" (b)
    S_aa = (xa - xa ** 2 / n_c) / (n_c - 1)
    S_bb = (xb - xb ** 2 / n_c) / (n_c - 1)
    S_ab = (xa - xa * xb / n_c) / (n_c - 1)              # a * b = a: a true positive is a positive
    # turn per-person variances into variances of the estimated cell totals: N^2 (1 - n/N) / n
    total_factor = N_c ** 2 * (1 - n_c / N_c) / n_c      # variance factor of an estimated total, with FPC
    ##print("total_factor * S_aa, total_factor * S_ab, total_factor * S_bb", total_factor * S_aa, total_factor * S_ab, total_factor * S_bb)

    return total_factor * S_aa, total_factor * S_ab, total_factor * S_bb


def linearised_quantities(xa, xb, n_c, N_c, Mg, V, min_pos=10):
    """All quantities of the linearised estimating function used by Delta and Fieller.

    V = (Var A_c, Cov(A_c, B_c), Var B_c) per cell. The estimating function of group g,
    psi_g(d) = A_g - (d + theta_r) B_g - rho_g (A_r - theta_r B_r), is linear in the cell
    totals; its variance is a sum over cells (delta method, cells sampled independently).
    """
    # add an axis so the per-cell variances line up with (R, G, C) arrays
    ##print("len(V)", len(V)) # V are the three cell covariences : length is 3
    ##print("V[0].shape", V[0].shape) # V[0].shape (500, 8)
    ##print("V[1].shape", V[1].shape) # V[1].shape (500, 8) 
    ##print("V[2].shape", V[2].shape) # V[2].shape (500, 8)

    VAA, VAB, VBB = (v[:, None, :] for v in V) # These three quantities describe the uncertainty of the estimated cell totals A_c and B_c.
    # VAA = Var(A), VBB = var(B), VAB = cov (AB)

    ##print("VAA.shape", VAA.shape) # VAA.shape (500, 1, 8)
    ##print("VBB.shape", VBB.shape) # VBB.shape (500, 1, 8)
    ##print("VAB.shape", VAB.shape) # VAB.shape (500, 1, 8)

    A = N_c * xa / n_c        # for the cell, estimated total number of accepted true positives                           # estimated totals per cell
    B = N_c * xb / n_c          # for the cell, estimated total number of positives
    ##print("A.shape", A.shape) # A.shape (500, 8)
    ##print("B.shape", B.shape) # B.shape (500, 8)

    A_group = A @ Mg.T       # A_group.shape (500, 26) # group totals, (R, G)
    B_group = B @ Mg.T       # B_group.shape (500, 26)

    ##print("Mg.shape", Mg.shape) # Mg.shape (26, 8)

    ##print("A_group.shape", A_group.shape)
    ##print("B_group.shape", B_group.shape)

    A_reference = A.sum(-1)              #A_reference.shape (500,)                # totals for everyone, (R,) # total accepted estimated imn the sample
    B_reference = B.sum(-1) #A_reference.shape (500,)   # total population in the sample


    ##print("A_reference.shape", A_reference.shape)
    ##print("B_reference.shape", B_reference.shape)


    ##print("A_reference.shape", A_reference.shape) 
    ##print("B_reference.shape", B_reference.shape)
    theta_reference = A_reference / B_reference          # TPR of everyone
    ##print("theta_reference.shape", theta_reference.shape) # theta_reference.shape (500,)
    ##print("B_reference[:, None]  .shape", B_reference[:, None]  .shape) # B_reference[:, None]  .shape (500, 1)
    rho = B_group / B_reference[:, None]                 # group's share of all positives
    ##print("rho.shape", rho.shape)   #rho.shape (500, 26)
    # estimated disparity; NaN for groups without positives
    whatIsHappeningHere = np.where(B_group > 0, B_group, np.nan) # That line protects a division against dividing by zero. Dividing by NaN gives NaN instead, which honestly marks the value as “undefined”. Later code can then detect it with np.isnan(...) and, for example, give that group the uninformative interval [−1, 1].

    D_hat = A_group / np.where(B_group > 0, B_group, np.nan) - theta_reference[:, None]

    ##print("D_hat.shape", D_hat.shape) # D_hat.shape (500, 26)

    ##print("Mg[None].shape", Mg[None].shape) # Mg[None].shape (1, 26, 8)
    ##print("rho[..., None].shape", rho[..., None].shape)  # rho[..., None].shape (500, 26, 1)
    alpha = Mg[None] - rho[..., None] # alpha.shape (500, 26, 8) # alpha holds the weights that turn the cell counts into a group’s disparity. For group g and cell c: α_gc = 1{c ∈ g} − ρ_g, where ρ_g = B_g / B_r (the group’s share of all positives). So the weight is 1 − ρ_g for a cell inside the group and −ρ_g for a cell outside it.
    # gives each cell’s weight on its accepted positives A_c
    
    '''
    Mg is the membership matrix (groups × cells: 1 if the cell belongs to the group, 0 otherwise), and rho is each group’s share of all positives, ρ_g, for every sample (samples × groups).
    [None] and [..., None] add dimensions so the two broadcast to one array of shape samples × groups × cells, with alpha[r, g, c] = 1{c ∈ g} − ρ_g.
    This is each cell’s weight in the group’s disparity. A cell inside the group counts 1 − ρ_g (it affects both the group TPR and the population TPR). A cell outside the group counts −ρ_g (it affects only the population TPR).
    '''

    ##print("alpha.shape", alpha.shape)
    ##print("theta_reference[:, None, None].shape", theta_reference[:, None, None].shape) # theta_reference[:, None, None].shape (500, 1, 1)
    ##print("theta_reference[:, None].shape", theta_reference[:, None].shape) # theta_reference[:, None].shape (500, 1)
    ##print("(rho * theta_reference[:, None])[..., None].shape", (rho * theta_reference[:, None])[..., None].shape)  # (rho * theta_reference[:, None])[..., None].shape (500, 26, 1)
    ##print("(-theta_reference[:, None, None] * Mg[None]).shape", (-theta_reference[:, None, None] * Mg[None]).shape ) # (-theta_reference[:, None, None] * Mg[None]).shape (500, 26, 8)
    beta = -theta_reference[:, None, None] * Mg[None] + (rho * theta_reference[:, None])[..., None]
    ##print("beta.shape", beta.shape) # beta.shape (500, 26, 8)
    #beta gives each cell’s weight on its positives B_c
    # (rho * theta_reference[:, None])[..., None] : 
    # So β is just α multiplied by −θ_r.

    # α_gc tells you how much the disparity moves when that cell has one more accepted positive (Â_c + 1);
    # β_gc tells you how much it moves when that cell has one more positive (B̂_c + 1), before dividing by B̂_g.

    # pieces of Var psi_g(d) as a quadratic in d (used by Fieller)
    V00 = (alpha ** 2 * VAA + 2 * alpha * beta * VAB + beta ** 2 * VBB).sum(-1)   # constant term
    V0B = (Mg[None] * (alpha * VAB + beta * VBB)).sum(-1)                         # term linear in d
    VBB_group = V[2] @ Mg.T                                                        # term in d^2
    ##print("V00.shape", V00.shape) # V00.shape (500, 26)
    ##print("V0B.shape", V0B.shape) # V0B.shape (500, 26)
    ##print("VBB_group.shape", VBB_group.shape) # V0B.shape (500, 26)

    # variance at d = D_hat, cell by cell (used by Delta and for the degrees of freedom)
    D_finite = np.where(np.isfinite(D_hat), D_hat, 0.0) # If D_hat is a valid finite number, keep it. Otherwise replace it temporarily with 0.0.
    ##print("D_finite.shape", D_finite.shape)
    beta_at_D = beta - D_finite[..., None] * Mg[None] # We previously calculated how uncertainty in each cell’s positive count B_c affects the estimating function at d=0. Now evaluate that effect at the actually observed disparity d=\hat D_g.
    ##print("beta_at_D.shape", beta_at_D.shape)# beta_at_D.shape (500, 26, 8)
    per_cell = alpha ** 2 * VAA + 2 * alpha * beta_at_D * VAB + beta_at_D ** 2 * VBB # Given our actually observed disparity \hat D_g, how much variance does each cell contribute?
    # Satterthwaite degrees of freedom
    # (few effective observations -> few degrees of freedom -> larger t critical value)
    ##print("per_cell.shape", per_cell.shape) # per_cell.shape (500, 26, 8)
    dof = per_cell.sum(-1) ** 2 / np.maximum((per_cell ** 2 / np.maximum(n_c - 1, 1)).sum(-1), 1e-300) # \boxed{\text{low DoF} \Rightarrow \text{less confidence in estimated variance} \Rightarrow \text{larger critical value}}
    # It comes from the Welch–Satterthwaite approximation (often just called the Satterthwaite approximation). The formula was developed to assign an approximate degrees of freedom to a variance estimate that is a sum of several independently estimated variance components.
    # minimum-information rule, as in the score intervals
    sampled_positives_in_group = xb @ Mg.T
    gate = ((sampled_positives_in_group >= min_pos) & (xb.sum(-1)[:, None] >= min_pos)
            & (B_group > 0) & (B_reference[:, None] > 0) & np.isfinite(D_hat))
    # delta-method variance of D_hat: Var(psi) / B_g^2
    variance_of_D = per_cell.sum(-1) / np.where(B_group > 0, B_group, np.nan) ** 2
    # everything bundled in one dictionary (short keys as in the original code)
    ##print("V.shape", V.shape)

    return dict(Dh=D_hat, Bg=B_group, th=theta_reference, V00=V00, V0B=V0B, VBBg=VBB_group,
                varD=variance_of_D, df=dof, gate=gate, npos=sampled_positives_in_group, m_r=xb.sum(-1))


def t_critical_value(a_side, dof):
    # Student-t critical value for the given degrees of freedom (kept between 1 and 10 million)
    return stats.t.ppf(1 - a_side, np.clip(dof, 1, 1e7))


def _symmetric(P, critical_value, variance):
    # symmetric interval: estimate +- critical value x standard error
    standard_error = np.sqrt(np.clip(np.nan_to_num(variance), 0, None))
    # where the gate is closed, the "no information" interval [-1, 1]
    L = np.where(P["gate"], np.clip(P["Dh"] - critical_value * standard_error, -1, 1), -1.0)
    U = np.where(P["gate"], np.clip(P["Dh"] + critical_value * standard_error, -1, 1), 1.0)
    return L, U


def naive_wald(xa, xb, n_c, N_c, Mg, a_side, min_pos=10):
    """Adds the binomial variances of the group and reference TPRs as if independent."""
    P = linearised_quantities(xa, xb, n_c, N_c, Mg, cell_covariances(xa, xb, n_c, N_c), min_pos)
    tpr_group = P["Dh"] + P["th"][:, None]               # TPR_g = D_hat + TPR of everyone
    tpr_reference = P["th"][:, None]
    # textbook variance p(1-p)/n for each rate, simply added (ignores that the group is part of everyone)
    variance = (tpr_group * (1 - tpr_group) / np.maximum(P["npos"], 1)
                + tpr_reference * (1 - tpr_reference) / P["m_r"][:, None])
    return _symmetric(P, stats.norm.ppf(1 - a_side), variance)


def delta_wald(xa, xb, n_c, N_c, Mg, a_side, min_pos=10):
    """Wald interval with the delta-method variance (covariance and FPC included)."""
    P = linearised_quantities(xa, xb, n_c, N_c, Mg, cell_covariances(xa, xb, n_c, N_c), min_pos)
    # same shape of interval as naive Wald, but with the better variance varD
    return _symmetric(P, stats.norm.ppf(1 - a_side), P["varD"])


def fieller(xa, xb, n_c, N_c, Mg, a_side, min_pos=10):
    """Fieller: keep every d with B_g^2 (D_hat - d)^2 <= c^2 Var psi_g(d); a quadratic inequality."""
    P = linearised_quantities(xa, xb, n_c, N_c, Mg, cell_covariances(xa, xb, n_c, N_c), min_pos)
    critical_value = t_critical_value(a_side, P["df"])
    c2 = critical_value ** 2
    Bg2 = P["Bg"] ** 2
    # write the inequality as qa d^2 - 2 qb d + qc <= 0 and collect its coefficients
    qa = Bg2 - c2 * P["VBBg"]
    qb = Bg2 * P["Dh"] - c2 * P["V0B"]
    qc = Bg2 * P["Dh"] ** 2 - c2 * P["V00"]
    discriminant = qb ** 2 - qa * qc
    # the kept d's form a finite interval only if the parabola opens upwards and has real roots
    bounded = P["gate"] & (qa > 0) & (discriminant >= 0)        # otherwise the set is unbounded -> [-1, 1]
    root = np.sqrt(np.where(bounded, discriminant, 0.0))
    qa_safe = np.where(bounded, qa, 1.0)                 # avoid dividing by zero where not bounded
    # the two roots of the quadratic are the interval ends
    L = np.where(bounded, np.clip((qb - root) / qa_safe, -1, 1), -1.0)
    U = np.where(bounded, np.clip((qb + root) / qa_safe, -1, 1), 1.0)
    return L, U


# =====================================================================================
# 5. M8: the purpose-built null-restricted score interval
# =====================================================================================

# grid of log(degrees of freedom) from log(1) to log(10 million); used to look up t critical values quickly
_LOG_DOF_GRID = np.linspace(0, np.log(1e7), 4000)


def t_quantile_table(a_side):
    """Student-t critical values on a fine grid of log degrees of freedom (looked up by interpolation)."""
    # computing stats.t.ppf for millions of candidates is slow; a table + interpolation is fast
    return stats.t.ppf(1 - a_side, np.exp(_LOG_DOF_GRID))


def m8(xa, xb, n_c, N_c, Mg, a_side, t_table, K=2.0, min_pos=10, grid_step=0.10, n_bisect=12, use_fpc=True):
    """M8: keep every candidate d that a test of D_g = d does not reject.

    The test uses the variance of the estimating function evaluated at cell TPRs that are moved,
    as little as possible, so that they satisfy D_g = d (null restriction), with smoothed cell rates
    (K pseudo-observations), the finite-population correction and Satterthwaite t critical values.
    use_fpc=False removes ONLY the factor (1 - n_c / N_c): the ablation of the paper.

    Procedure: (1) test every point of a coarse grid on [-1, 1]; (2) around the estimate, find the
    first rejected grid point on each side; (3) refine each end point by bisection.
    """
    R, C = xa.shape                                      # audits, cells
    G = Mg.shape[0]                                      # groups

    # ---- estimates ------------------------------------------------------------------
    A = N_c * xa / n_c                                   # estimated cell totals of accepted positives
    B = N_c * xb / n_c                                   # estimated cell totals of positives
    A_group = A @ Mg.T
    B_group = B @ Mg.T
    A_reference = A.sum(-1)
    B_reference = B.sum(-1)
    theta = A_reference / B_reference                    # TPR of everyone
    rho = B_group / B_reference[:, None]                 # group's share of all positives
    B_group_nan = np.where(B_group > 0, B_group, np.nan)
    D_hat = A_group / B_group_nan - theta[:, None]       # estimated disparity of every group

    # ---- smoothed cell rates: K pseudo-observations towards the pooled rates ------------
    # (avoids rates of exactly 0 or 1 in small cells, which would give zero variance)
    if K > 0:
        SB = B.sum(-1, keepdims=True)
        pooled_prevalence = np.maximum(SB, 1.0) / N_c.sum()          # share of positives overall
        pooled_tpr = A.sum(-1, keepdims=True) / np.maximum(SB, 1.0)  # TPR overall
        prevalence = (xb + K * pooled_prevalence) / (n_c + K)        # smoothed share of positives per cell
        cell_tpr = (xa + K * pooled_tpr) / (xb + K)                  # smoothed TPR per cell
    else:
        prevalence = xb / n_c
        cell_tpr = np.where(xb > 0, xa / np.maximum(xb, 1), theta[:, None])

    # ---- variance factor of an estimated cell total ------------------------------------
    if use_fpc:
        f = N_c ** 2 * (1 - n_c / N_c) / (n_c - 1)       # with the finite-population correction
    else:
        f = N_c ** 2 / (n_c - 1)                         # ablation: the same without (1 - n_c / N_c)

    # coefficient of A_c in the estimating function (as in linearised_quantities)
    alpha = Mg[None] - rho[..., None]
    # direction in which the cell TPRs are moved to satisfy the null hypothesis
    w = np.nan_to_num(Mg[None] / B_group_nan[..., None] - 1 / B_reference[:, None, None])
    # how much D changes per unit step in that direction (used to scale the step)
    sw = (B[:, None, :] * w ** 2).sum(-1)
    # sw = inf: the group contains every cell with sampled positives, so the sample carries
    # no information on D_g -> abstain ([-1, 1])
    sw = np.where(sw > 0, sw, np.inf)

    # minimum-information rule (plus the technical conditions above)
    sampled_positives_in_group = xb @ Mg.T
    gate = ((sampled_positives_in_group >= min_pos) & (xb.sum(-1)[:, None] >= min_pos)
            & (B_group > 0) & np.isfinite(D_hat) & np.isfinite(sw))
    D_used = np.where(gate, D_hat, 0.0)                  # placeholder 0 where the gate is closed

    # precomputed pieces that do not depend on the candidate d
    # (the "_e" versions have an extra axis so that they broadcast against (grid, R, G, C))
    fB = f * prevalence * (1 - prevalence)
    n_minus_1 = np.maximum(n_c - 1, 1)
    alpha2 = alpha * alpha
    two_alpha = 2 * alpha
    f_one_minus_prev = f * (1 - prevalence)
    cell_tpr_e = cell_tpr[:, None, :]
    prevalence_e = prevalence[:, None, :]
    fB_e = fB[:, None, :]
    f_one_minus_prev_e = f_one_minus_prev[:, None, :]
    rho_theta = (rho * theta[:, None])[..., None]

    def test_statistic(d):
        """For candidates d (shape (..., R, G)): left-hand side B_g^2 (D_hat - d)^2, the variance V of
        the estimating function at the null-restricted cell TPRs, and log Satterthwaite d.o.f."""
        # step size needed to move the cell TPRs from "fits D_hat" to "fits d"
        kappa = (d - D_used) / sw
        # null-restricted cell TPRs (kept inside [0, 1])
        restricted_tpr = np.clip(cell_tpr_e + kappa[..., None] * w, 0.0, 1.0)
        pA = prevalence_e * restricted_tpr               # share of accepted positives per cell under the null
        beta = rho_theta - (d + theta[:, None])[..., None] * Mg   # coefficient of B_c at candidate d
        # variance contribution of every cell, then summed over cells
        per_cell = pA * (alpha2 * (f * (1 - pA)) + two_alpha * beta * f_one_minus_prev_e) + beta * beta * fB_e
        V = per_cell.sum(-1)
        # Satterthwaite degrees of freedom (on the log scale, for the table look-up)
        dof = V * V / np.maximum((per_cell * per_cell / n_minus_1).sum(-1), 1e-300)
        log_dof = np.log(np.clip(dof, 1, 1e7))
        # squared distance between estimate and candidate, scaled by B_g^2
        lhs = B_group ** 2 * (D_used - d) ** 2
        return lhs, V, log_dof

    # ---- step 1: test every point of the coarse grid -----------------------------------
    grid = np.arange(-1, 1 + 1e-9, grid_step)            # -1.0, -0.9, ..., 1.0
    grid_size = len(grid)
    candidates = np.broadcast_to(grid[:, None, None], (grid_size, R, G)).copy()
    lhs_grid, V_grid, log_dof_grid = test_statistic(candidates)
    critical_grid = np.interp(log_dof_grid, _LOG_DOF_GRID, t_table)   # t critical value for each test
    # a candidate is kept ("accepted") if  distance^2 <= critical^2 x variance
    accepted = lhs_grid <= critical_grid ** 2 * V_grid               # (grid, R, G)
    accepted = np.moveaxis(accepted, 0, -1)                          # (R, G, grid)
    accepted |= np.abs(grid - D_used[..., None]) < 1e-9              # the estimate itself is always kept

    # ---- step 2: first rejected grid point on each side of the estimate ----------------
    first_index_above = np.searchsorted(grid, D_used, side="right")   # (R, G)
    positions = np.arange(grid_size)
    inner_points, outer_points, has_end = [], [], []
    for direction in (-1, 1):                            # -1: search to the left, +1: to the right
        if direction < 0:
            on_this_side = positions < first_index_above[..., None]
            distance = (first_index_above[..., None] - 1) - positions
        else:
            on_this_side = positions >= first_index_above[..., None]
            distance = positions - first_index_above[..., None]
        rejected = on_this_side & ~accepted
        # number of grid steps to the nearest rejected point (a large number if none is rejected)
        nearest_rejection = np.where(rejected, distance, grid_size + 5).min(-1)     # (R, G)
        found = nearest_rejection < grid_size + 5        # True: this side ends before -1 / +1
        if direction < 0:
            last_accepted = first_index_above - nearest_rejection
            first_rejected = first_index_above - 1 - nearest_rejection
        else:
            last_accepted = first_index_above + nearest_rejection - 1
            first_rejected = first_index_above + nearest_rejection
        # the interval end lies between the last accepted point ("inner") and the first rejected one ("outer")
        inner = np.where(nearest_rejection == 0, D_used, grid[np.clip(last_accepted, 0, grid_size - 1)])
        outer = np.where(found, grid[np.clip(first_rejected, 0, grid_size - 1)], inner)
        inner_points.append(inner)
        outer_points.append(outer)
        has_end.append(found)
    accepted_side = np.stack(inner_points)        # (2 sides, R, G): known accepted points
    rejected_side = np.stack(outer_points)        # known rejected points
    has_end = np.stack(has_end)                   # False: the side runs up to -1 or +1

    # ---- step 3: bisection between the last accepted and the first rejected point ------
    for _ in range(n_bisect):
        middle = (accepted_side + rejected_side) / 2
        lhs, V, log_dof = test_statistic(middle)
        critical = np.interp(log_dof, _LOG_DOF_GRID, t_table)
        is_accepted = lhs <= critical ** 2 * V
        # move whichever side the middle point belongs to; the bracket halves each time
        accepted_side = np.where(has_end & is_accepted, middle, accepted_side)
        rejected_side = np.where(has_end & ~is_accepted, middle, rejected_side)

    # the interval ends are the outermost accepted points (or -1 / +1 if a side never ends)
    L = np.where(has_end[0], accepted_side[0], -1.0)
    U = np.where(has_end[1], accepted_side[1], 1.0)
    # minimum-information rule: closed gate -> [-1, 1]
    L = np.where(gate, np.clip(L, -1, 1), -1.0)
    U = np.where(gate, np.clip(U, -1, 1), 1.0)
    return L, U


def m8_with_rules(xa, xb, n_c, N_c, Mg, a_side, t_table, min_pos_list=(10, 1), **settings):
    """M8 computed once without the minimum-information rule, then gated by each rule in min_pos_list."""
    # M8 is slow, so it is computed only once (min_pos=1) ...
    L, U = m8(xa, xb, n_c, N_c, Mg, a_side, t_table, min_pos=1, **settings)
    sampled_positives_in_group = xb @ Mg.T
    sampled_positives_total = xb.sum(-1)[:, None]
    out = {}
    # ... and each rule then only replaces the intervals of groups with too few positives by [-1, 1]
    for min_pos in min_pos_list:
        enough = (sampled_positives_in_group >= min_pos) & (sampled_positives_total >= min_pos)
        out[min_pos] = (np.where(enough, L, -1.0), np.where(enough, U, 1.0))
    return out


# =====================================================================================
# 6. Simulation-based intervals: rescaling bootstrap and Bayesian
# =====================================================================================

def rescaling_bootstrap(xa, xb, n_c, N_c, Mg, a_side, rng, replicates=4000, min_pos=10, chunk=100):
    """Rao-Wu rescaling bootstrap with percentile end points. Repetitions are processed in chunks
    of 100 to keep memory small (the chunking does not change the random draws' order)."""
    lowers, uppers = [], []
    # process the audits 100 at a time (4,000 replicates x 100 audits x 8 cells already is a big array)
    for start in range(0, xa.shape[0], chunk):
        #print("start", start)
        #print("a_side", a_side)
        L, U = _bootstrap_chunk(xa[start:start + chunk], xb[start:start + chunk], n_c, N_c, Mg, a_side,
                                rng, replicates, min_pos)
        lowers.append(L)
        uppers.append(U)
    # glue the chunks back together into (R, G) arrays
    return np.concatenate(lowers), np.concatenate(uppers)


def _bootstrap_chunk_backup(xa, xb, n_c, N_c, Mg, a_side, rng, replicates, min_pos):
    reps_in_chunk = xa.shape[0]
    number_of_cells = len(N_c)
    # only needed for the minimum-information gate

    check = cell_covariances(xa, xb, n_c, N_c)


    P = linearised_quantities(xa, xb, n_c, N_c, Mg, cell_covariances(xa, xb, n_c, N_c), min_pos)
    ##print("P here ", len(P))
    ##print("P[0].shape", P[0].shape)
    # re-draw m_c = n_c - 1 people with replacement within each sampled cell
    m = (n_c - 1).astype(np.int64)
    shape = (replicates, reps_in_chunk, number_of_cells)
    # how many of the re-drawn people are true positives (rate = observed share in the sample)
    k_true_positives = rng.binomial(np.broadcast_to(m, shape), np.broadcast_to(xa / n_c, shape))
    # among the rest, how many are false negatives
    p_false_negative = np.where(n_c - xa > 0, (xb - xa) / np.maximum(n_c - xa, 1), 0.0)   # P(FN | not TP)
    k_false_negatives = rng.binomial(m - k_true_positives, np.broadcast_to(p_false_negative, shape))

    # rescale so that the spread matches sampling without replacement
    # (s shrinks the deviation from the observed rate; s = 0 when the whole cell is labelled)
    s = np.sqrt(1 - n_c / N_c)
    A_star = (N_c * (xa / n_c + s * (k_true_positives / m - xa / n_c))).astype(np.float32)
    B_star = (N_c * (xb / n_c + s * ((k_true_positives + k_false_negatives) / m - xb / n_c))).astype(np.float32)
    Mf = Mg.T.astype(np.float32)
    # disparity of every group in every bootstrap replicate
    D_star = (A_star @ Mf) / (B_star @ Mf) - (A_star.sum(-1) / B_star.sum(-1))[..., None]   # (B, reps, G)
    # sort the replicate values so that quantiles can be read off
    D_star = np.sort(np.moveaxis(D_star, 0, -1), axis=-1)                                  # NaNs sort last
    number_valid = np.isfinite(D_star).sum(-1)           # replicates that gave a usable value

    def quantile(p):
        # the p-quantile of the sorted valid values, with linear interpolation between neighbours
        h = (np.maximum(number_valid, 1) - 1) * p
        lo = np.floor(h).astype(int)
        hi = np.minimum(lo + 1, np.maximum(number_valid, 1) - 1)
        value_lo = np.take_along_axis(D_star, lo[..., None], -1)[..., 0]
        value_hi = np.take_along_axis(D_star, hi[..., None], -1)[..., 0]
        return value_lo + (h - lo) * (value_hi - value_lo)

    # usable only if the gate is open and almost all replicates gave a value
    ok = P["gate"] & (number_valid >= 0.99 * replicates)
    # percentile interval: cut off a share a_side in each tail
    L = np.where(ok, np.clip(quantile(a_side), -1, 1), -1.0)
    U = np.where(ok, np.clip(quantile(1 - a_side), -1, 1), 1.0)
    return L, U


def _bootstrap_chunk(xa, xb, n_c, N_c, Mg, a_side, rng, replicates, min_pos):
    """
    Rao-Wu rescaling bootstrap interval for the disparity D_g of every group.

    BIG IDEA (for a high schooler):
      We labelled only a sample of people. To learn how much our estimate could have
      changed with a different sample, we pretend our sample IS the population and draw
      many fake samples from it ("bootstrap replicates"). For each fake sample we
      recompute the disparity of every group. The spread of these fake disparities shows
      how uncertain our real estimate is. The interval is the middle part of that spread.

    INPUTS (R = number of real audit samples processed together in this chunk,
            C = number of cells, G = number of groups):
      xa        (R, C)  in each real sample and cell: labelled people who are POSITIVE and ACCEPTED
                        (true positives, TP)
      xb        (R, C)  in each real sample and cell: labelled people who are POSITIVE
                        (accepted or rejected)
      n_c       (C,)    how many people were labelled in each cell
      N_c       (C,)    how many people the cell has in the whole population
      Mg        (G, C)  membership matrix: Mg[g, c] = 1 if cell c belongs to group g, else 0
      a_side            error allowed in EACH tail of the interval (Bonferroni: alpha / (2G))
      rng               random number generator (so the results are reproducible)
      replicates        how many fake (bootstrap) samples to draw, e.g. 4,000
      min_pos           minimum number of sampled positives needed (minimum-information rule)

    OUTPUT:
      L, U      (R, G)  lower and upper end of the interval for every real sample and group
    """

    # ---------------------------------------------------------------------------------
    # Step 0: sizes we need later
    # ---------------------------------------------------------------------------------
    reps_in_chunk = xa.shape[0]          # R: how many real audit samples we handle at once
    number_of_cells = len(N_c)           # C: how many cells the population is split into

    # Variances and covariance of the estimated cell totals.
    # NOTE: 'check' is computed but never used below; it can be deleted without changing results.
    check = cell_covariances(xa, xb, n_c, N_c)

    # We only need one thing from linearised_quantities here: the "gate".
    # The gate says, for every sample and group, whether the group has enough sampled
    # positives (at least min_pos) to get a real interval (minimum-information rule).
    P = linearised_quantities(xa, xb, n_c, N_c, Mg, cell_covariances(xa, xb, n_c, N_c), min_pos)

    # ---------------------------------------------------------------------------------
    # Step 1: draw the fake samples, cell by cell
    # ---------------------------------------------------------------------------------
    # In each cell we re-draw m_c = n_c - 1 people WITH replacement from the n_c labelled
    # people (with replacement = a person can be picked twice).
    # Using n_c - 1 instead of n_c is part of the Rao-Wu recipe: it makes the spread of the
    # fake samples match the correct variance formula.
    m = (n_c - 1).astype(np.int64)

    # Shape of all random numbers: one value per (fake sample, real sample, cell).
    shape = (replicates, reps_in_chunk, number_of_cells)

    # Every labelled person is one of three kinds:
    #   TP = positive and accepted       (there are xa of them)
    #   FN = positive but rejected       (there are xb - xa of them)
    #   other = negative                 (the rest)
    # Drawing m people with replacement and counting the kinds can be done in two steps.

    # Step 1a: how many of the m re-drawn people are TP?
    # Each draw is a TP with probability xa / n_c (the share of TPs among the labelled people).
    # The number of TPs among m draws is therefore binomial(m, xa / n_c).
    k_true_positives = rng.binomial(np.broadcast_to(m, shape), np.broadcast_to(xa / n_c, shape))
    ##print("k_true_positives", k_true_positives)
    ##print("k_true_positives.shape", k_true_positives.shape) # k_true_positives.shape (4000, 100, 8) , every number indicates number of true positives

    # Step 1b: among the re-drawn people who are NOT TP, how many are FN?
    # Among the labelled non-TP people (n_c - xa of them), the share of FN is
    # (xb - xa) / (n_c - xa). If there are no non-TP people, this share is set to 0.
    p_false_negative = np.where(n_c - xa > 0, (xb - xa) / np.maximum(n_c - xa, 1), 0.0)   # P(FN | not TP)
    # The remaining m - k_true_positives draws are split into FN and negatives by a binomial draw.
    k_false_negatives = rng.binomial(m - k_true_positives, np.broadcast_to(p_false_negative, shape))
    ##print("k_false_negatives", k_false_negatives)
    ##print("k_false_negatives.shape", k_false_negatives.shape)
    # ---------------------------------------------------------------------------------
    # Step 2: turn each fake sample into fake population totals, with the FPC
    # ---------------------------------------------------------------------------------
    # A plain bootstrap would act as if the population were infinite. But we labelled
    # without replacement, and sometimes a large share of the cell, so the true uncertainty
    # is SMALLER. The factor s = sqrt(1 - f_c), with f_c = n_c / N_c the labelled share,
    # shrinks every fake sample towards the real sample:
    #   f_c small  -> s close to 1 -> almost no shrinking
    #   f_c = 1    -> s = 0        -> every fake sample equals the real one (no uncertainty)
    # This is the finite-population correction inside the bootstrap.
    s = np.sqrt(1 - n_c / N_c)

    # Fake total of accepted positives in each cell:
    #   real share of TPs (xa / n_c)
    #   + s * (how far the fake share k_TP / m is from the real share)
    #   then multiplied by N_c to go from "share of labelled people" to "number in the cell".
    A_star = (N_c * (xa / n_c + s * (k_true_positives / m - xa / n_c))).astype(np.float32)
    #print("A_star.shape", A_star.shape)
    # Fake total of positives (TP + FN) in each cell, built the same way.
    B_star = (N_c * (xb / n_c + s * ((k_true_positives + k_false_negatives) / m - xb / n_c))).astype(np.float32)
    #print("B_star.shape", B_star.shape)
    # ---------------------------------------------------------------------------------
    # Step 3: compute the disparity of every group in every fake sample
    # ---------------------------------------------------------------------------------
    # Mf has shape (C, G). Multiplying cell totals by Mf adds up the cells of each group.
    Mf = Mg.T.astype(np.float32)

    # D* = (group TPR) - (TPR of everyone)
    #   group TPR    = (accepted positives of the group) / (positives of the group)
    #   everyone TPR = (all accepted positives) / (all positives)
    # [..., None] adds a group axis so "everyone" can be subtracted from every group.
    # Result shape: (replicates, R, G). If a group has 0 positives, the division gives NaN.
    D_star = (A_star @ Mf) / (B_star @ Mf) - (A_star.sum(-1) / B_star.sum(-1))[..., None]   # (B, reps, G)
    #print("D_star.shape", D_star.shape) # D_star.shape (4000, 100, 26)
    # ---------------------------------------------------------------------------------
    # Step 4: sort the fake disparities so that we can read off percentiles
    # ---------------------------------------------------------------------------------
    # Move the "replicates" axis to the end -> shape (R, G, replicates), then sort it.
    # NaN values (unusable replicates) are sorted to the end.
    D_star = np.sort(np.moveaxis(D_star, 0, -1), axis=-1)                                  # NaNs sort last
    #print("after sorting D_star.shape", D_star.shape) # after sorting D_star.shape (100, 26, 4000)

    # How many fake values are real numbers (not NaN) for each sample and group.
    number_valid = np.isfinite(D_star).sum(-1)           # replicates that gave a usable value
    #print("number_valid.shape", number_valid.shape)

    def quantile(p):
        """
        Value below which a share p of the valid sorted values lies.
        Example: p = 0.001 with 4,000 values -> about the 4th smallest value.
        If the position falls between two values, we interpolate on a straight line.
        """
        # Position in the sorted list (0 = smallest). With n valid values the positions
        # are 0 ... n-1, so the p-quantile sits at position (n - 1) * p.
        h = (np.maximum(number_valid, 1) - 1) * p
        lo = np.floor(h).astype(int)                                    # neighbour just below
        hi = np.minimum(lo + 1, np.maximum(number_valid, 1) - 1)        # neighbour just above (stay in range)
        value_lo = np.take_along_axis(D_star, lo[..., None], -1)[..., 0]  # value at the lower position
        value_hi = np.take_along_axis(D_star, hi[..., None], -1)[..., 0]  # value at the upper position
        # Linear interpolation: move from value_lo towards value_hi by the fractional part of h.
        return value_lo + (h - lo) * (value_hi - value_lo)

    # ---------------------------------------------------------------------------------
    # Step 5: build the percentile interval
    # ---------------------------------------------------------------------------------
    # A group gets a real interval only if
    #   (a) the minimum-information gate is open (enough sampled positives), and
    #   (b) at least 99% of the fake samples gave a usable (non-NaN) disparity.
    ok = P["gate"] & (number_valid >= 0.99 * replicates)
    #print("ok.shape", ok.shape)

    # Percentile interval: cut off a share a_side of the fake values at the bottom (L)
    # and at the top (U). np.clip keeps the ends inside [-1, 1], the range of a disparity.
    # Groups that are not 'ok' get the uninformative interval [-1, 1] (always unresolved).
    L = np.where(ok, np.clip(quantile(a_side), -1, 1), -1.0)
    U = np.where(ok, np.clip(quantile(1 - a_side), -1, 1), 1.0)
    return L, U


def bayesian_finite_population_backup(xa, xb, n_c, N_c, Mg, a_side, rng, draws=4000, min_pos=10, chunk=50):
    """Jeffreys Beta(1/2, 1/2) priors on each cell's prevalence and TPR; the unlabelled people of each
    cell are imputed from the posterior predictive; equal-tailed intervals for D_g.
    For speed, Beta variates are drawn via float32 gammas and the imputed counts use a moment-matched
    normal approximation (clipped to the feasible range), exactly as in the original notebook."""
    R, C = xa.shape
    G = Mg.shape[0]
    # tables to fill with the interval ends
    L_all = np.empty((R, G))
    U_all = np.empty((R, G))
    probabilities = sorted({a_side, 1 - a_side})         # the two quantiles we need
    Mf = Mg.T.astype(np.float32)
    unlabelled = (N_c - n_c).astype(np.float32)          # people per cell we did NOT label
    f32 = np.float32

    def beta_draw(a, b, shape):
        # a Beta(a, b) random number = G_a / (G_a + G_b) with two Gamma random numbers
        ga = rng.standard_gamma(np.broadcast_to(a, shape).astype(f32), dtype=f32)
        gb = rng.standard_gamma(np.broadcast_to(b, shape).astype(f32), dtype=f32)
        return ga / (ga + gb)

    # process the audits 50 at a time to keep memory small
    for start in range(0, R, chunk):
        xa_chunk = xa[start:start + chunk]
        xb_chunk = xb[start:start + chunk]
        r = xa_chunk.shape[0]
        shape = (draws, r, C)
        # posterior draws (Jeffreys prior = +0.5 to each count):
        prevalence = beta_draw(xb_chunk + 0.5, n_c - xb_chunk + 0.5, shape)        # share of positives per cell
        tpr = beta_draw(xa_chunk + 0.5, xb_chunk - xa_chunk + 0.5, shape)            # TPR per cell
        # imputed positives and accepted positives among the unlabelled people
        mean_B = unlabelled * prevalence
        imputed_B = np.clip(mean_B + np.sqrt(mean_B * (1 - prevalence)) * rng.standard_normal(shape, dtype=f32),
                            0, unlabelled)
        mean_A = imputed_B * tpr
        imputed_A = np.clip(mean_A + np.sqrt(mean_A * (1 - tpr)) * rng.standard_normal(shape, dtype=f32),
                            0, imputed_B)
        # complete population = labelled people (known) + unlabelled people (imputed)
        A_total = xa_chunk.astype(f32) + imputed_A
        B_total = xb_chunk.astype(f32) + imputed_B
        # disparity of every group in every draw
        D = (A_total @ Mf) / np.maximum(B_total @ Mf, 1e-9) - (A_total.sum(-1) / B_total.sum(-1))[..., None]
        # equal-tailed interval: the a_side and 1 - a_side quantiles over the draws
        Q = np.quantile(D, probabilities, axis=0)
        L_all[start:start + r] = Q[probabilities.index(a_side)]
        U_all[start:start + r] = Q[probabilities.index(1 - a_side)]

    # minimum-information rule
    sampled_positives_in_group = xb @ Mg.T
    gate = (sampled_positives_in_group >= min_pos) & (xb.sum(-1)[:, None] >= min_pos)
    L = np.where(gate, np.clip(L_all, -1, 1), -1.0)
    U = np.where(gate, np.clip(U_all, -1, 1), 1.0)
    return L, U


def bayesian_finite_population(xa, xb, n_c, N_c, Mg, a_side, rng, draws=4000, min_pos=10, chunk=50):
    """
    Bayesian finite-population interval for the disparity D_g of every group.

    BIG IDEA :
      We labelled only some people in each cell. The rest are unknown.
      Instead of a formula, we SIMULATE the unknown people many times:
        1. From the labelled people, guess plausible values for
             - the share of positives in the cell ("prevalence"), and
             - the share of positives who were accepted (the cell's TPR).
           The guesses vary from draw to draw, because we are not sure.
        2. Use these guesses to invent the labels of the UNLABELLED people.
        3. Add the known (labelled) and invented (unlabelled) people together.
           Now the whole population is "complete", and we can compute every
           group's disparity exactly.
        4. Repeat 4,000 times. The middle part of the 4,000 disparities is the interval.
      If most of a cell is labelled, only a few people are invented, so the
      results barely change: this is how the method handles the finite population.

    INPUTS (R = number of audit samples, C = number of cells, G = number of groups):
      xa        (R, C)  labelled people who are POSITIVE and ACCEPTED, per sample and cell
      xb        (R, C)  labelled people who are POSITIVE (accepted or not), per sample and cell
      n_c       (C,)    number of labelled people per cell
      N_c       (C,)    number of people per cell in the whole population
      Mg        (G, C)  membership matrix: Mg[g, c] = 1 if cell c belongs to group g
      a_side            error allowed in EACH tail of the interval (Bonferroni: alpha / (2G))
      rng               random number generator (makes the results reproducible)
      draws             number of simulated complete populations (default 4,000)
      min_pos           minimum number of sampled positives (minimum-information rule)
      chunk             how many audit samples to process at once (saves memory)

    OUTPUT:
      L, U      (R, G)  lower and upper end of the interval for every sample and group

    Technical notes (kept from the original notebook, for speed):
      - Beta random numbers are made from two Gamma random numbers in float32.
      - The invented counts use a normal approximation with the same mean and
        variance as the exact (binomial) count, cut to the possible range.
    """

    # ---------------------------------------------------------------------------------
    # Step 0: sizes and empty tables
    # ---------------------------------------------------------------------------------
    R, C = xa.shape            # R audit samples, C cells
    G = Mg.shape[0]            # G groups

    # Empty tables that we fill with the lower (L) and upper (U) interval ends.
    L_all = np.empty((R, G))
    U_all = np.empty((R, G))

    # The two percentiles we need: a_side (lower end) and 1 - a_side (upper end).
    # A set removes duplicates; sorted() puts them in increasing order.
    probabilities = sorted({a_side, 1 - a_side})

    # Mf (C, G): multiplying cell totals by Mf adds up the cells of each group.
    Mf = Mg.T.astype(np.float32)

    # Number of people in each cell whom we did NOT label. These will be simulated.
    unlabelled = (N_c - n_c).astype(np.float32)

    # Short name for the 32-bit float type (faster and uses less memory).
    f32 = np.float32

    def beta_draw(a, b, shape):
        """
        Draw random numbers from a Beta(a, b) distribution, a distribution of a share
        between 0 and 1. A standard trick: if G_a and G_b are Gamma random numbers with
        shapes a and b, then G_a / (G_a + G_b) follows Beta(a, b).
        """
        # Repeat the parameters to the requested shape, as 32-bit floats.
        a_full = np.broadcast_to(a, shape).astype(f32)
        b_full = np.broadcast_to(b, shape).astype(f32)
        # Two Gamma random numbers (first ga, then gb, as in the original order).
        ga = rng.standard_gamma(a_full, dtype=f32)
        gb = rng.standard_gamma(b_full, dtype=f32)
        # Their ratio is the Beta random number.
        return ga / (ga + gb)

    # ---------------------------------------------------------------------------------
    # Main loop: handle the audit samples in blocks of 'chunk' (e.g. 50) to save memory
    # ---------------------------------------------------------------------------------
    for start in range(0, R, chunk):

        # The labelled counts of the samples in this block.
        xa_chunk = xa[start:start + chunk]
        xb_chunk = xb[start:start + chunk]
        r = xa_chunk.shape[0]                 # samples in this block (the last block may be smaller)

        # One random value per (simulated population, sample, cell).
        shape = (draws, r, C)

        # ---------------------------------------------------------------
        # Step 1: guess plausible rates from the labelled people
        # ---------------------------------------------------------------
        # Jeffreys prior Beta(1/2, 1/2) = "add half a success and half a failure".
        # So the posterior for a share is Beta(successes + 0.5, failures + 0.5).

        # Prevalence (share of positives in the cell):
        #   successes = labelled positives        = xb
        #   failures  = labelled negatives        = n_c - xb
        prevalence = beta_draw(xb_chunk + 0.5, n_c - xb_chunk + 0.5, shape)
        #print("prevalence.shape", prevalence.shape)

        # TPR of the cell (share of positives who were accepted):
        #   successes = accepted positives        = xa
        #   failures  = rejected positives        = xb - xa
        tpr = beta_draw(xa_chunk + 0.5, xb_chunk - xa_chunk + 0.5, shape)
        #print("tpr.shape", tpr.shape)
        # ---------------------------------------------------------------
        # Step 2: invent the labels of the unlabelled people
        # ---------------------------------------------------------------
        # 2a. How many of the unlabelled people are POSITIVE?
        #     Exact model: binomial(unlabelled, prevalence).
        #     Fast approximation: normal with the same mean and spread:
        #        mean   = unlabelled * prevalence
        #        spread = sqrt(mean * (1 - prevalence))
        mean_B = unlabelled * prevalence
        spread_B = np.sqrt(mean_B * (1 - prevalence))
        noise_B = rng.standard_normal(shape, dtype=f32)         # random numbers around 0
        imputed_B = mean_B + spread_B * noise_B
        # The count must lie between 0 and the number of unlabelled people.
        imputed_B = np.clip(imputed_B, 0, unlabelled)

        # 2b. How many of these invented positives were ACCEPTED?
        #     Exact model: binomial(imputed_B, tpr); same normal approximation.
        mean_A = imputed_B * tpr
        spread_A = np.sqrt(mean_A * (1 - tpr))
        noise_A = rng.standard_normal(shape, dtype=f32)
        imputed_A = mean_A + spread_A * noise_A
        # Accepted positives must lie between 0 and the number of invented positives.
        imputed_A = np.clip(imputed_A, 0, imputed_B)

        # ---------------------------------------------------------------
        # Step 3: complete population = labelled (known) + unlabelled (invented)
        # ---------------------------------------------------------------
        # NOTE: no weights are needed here. We are not estimating from a sample any more:
        # every person in the cell is either labelled or simulated.
        A_total = xa_chunk.astype(f32) + imputed_A      # accepted positives per cell
        B_total = xb_chunk.astype(f32) + imputed_B      # positives per cell

        # ---------------------------------------------------------------
        # Step 4: disparity of every group in every simulated population
        # ---------------------------------------------------------------
        # Group totals: add up the cells of each group.
        A_group = A_total @ Mf                           # accepted positives per group
        B_group = B_total @ Mf                           # positives per group
        # Avoid dividing by 0: use at least a tiny number in the denominator.
        B_group_safe = np.maximum(B_group, 1e-9)
        tpr_group = A_group / B_group_safe               # TPR of each group

        # TPR of everyone: all accepted positives / all positives.
        tpr_everyone = A_total.sum(-1) / B_total.sum(-1)

        # Disparity = group TPR - everyone's TPR.
        # [..., None] adds a group axis so "everyone" is subtracted from every group.
        D = tpr_group - tpr_everyone[..., None]          # shape (draws, r, G)

        # ---------------------------------------------------------------
        # Step 5: equal-tailed interval from the simulated disparities
        # ---------------------------------------------------------------
        # For each sample and group, find the values below which a share a_side and
        # 1 - a_side of the simulated disparities lie (computed over the 'draws' axis).
        Q = np.quantile(D, probabilities, axis=0)

        # Store the lower end (a_side quantile) and upper end (1 - a_side quantile).
        lower_position = probabilities.index(a_side)
        upper_position = probabilities.index(1 - a_side)
        L_all[start:start + r] = Q[lower_position]
        U_all[start:start + r] = Q[upper_position]

    # ---------------------------------------------------------------------------------
    # Step 6: minimum-information rule
    # ---------------------------------------------------------------------------------
    # Number of labelled positives in each group (add up the group's cells).
    sampled_positives_in_group = xb @ Mg.T

    # A group gets a real interval only if
    #   (a) the group has at least min_pos labelled positives, and
    #   (b) the whole sample has at least min_pos labelled positives.
    group_has_enough = sampled_positives_in_group >= min_pos
    sample_has_enough = xb.sum(-1)[:, None] >= min_pos
    gate = group_has_enough & sample_has_enough

    # Groups that pass the gate keep their interval (cut to [-1, 1], the range of a disparity).
    # Groups that fail get the uninformative interval [-1, 1], so they stay unresolved.
    L = np.where(gate, np.clip(L_all, -1, 1), -1.0)
    U = np.where(gate, np.clip(U_all, -1, 1), 1.0)
    return L, U


# =====================================================================================
# 7. Audit decisions and evaluation
# =====================================================================================

# codes for the three possible audit decisions
NOT_RESOLVED, CERTIFIED_FAIR, VIOLATING = 0, 1, 2


def certify(L, U, epsilon=0.10):
    """0 = unresolved, 1 = certified fair (interval inside [-eps, eps]), 2 = violating (entirely outside)."""
    # both ends inside the tolerance band -> certified fair
    inside = (L >= -epsilon) & (U <= epsilon)
    outside = (U < -epsilon) | (L > epsilon) # if the upper bound is below mnegative epsilon then it is definitely fully outside, similarly if the lower bound is abiove positive epsilon , then also it is fuly outside.
    # inside -> 1; otherwise outside -> 2; otherwise (interval crosses an edge) -> 0
    return np.where(inside, CERTIFIED_FAIR, np.where(outside, VIOLATING, NOT_RESOLVED)).astype(np.int8)


def wilson_upper_bound(successes, n, z=1.96):
    """Upper end of the 95% Wilson interval for a simulated proportion (used for 'reliable')."""
    # the same Wilson formula as above; it allows for the simulation noise of only R audits
    p = successes / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n)) / d + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d


def evaluate(L, U, D, fair, epsilon=0.10):
    """All evaluation measures of one method in one configuration.

    L, U: intervals, shape (R, G); D: true disparities (G,) or (R, G); fair: |D| <= epsilon.
    """
    R = len(L)                                           # number of simulated audits

    fair_2d = np.broadcast_to(fair, L.shape)             # true fair/unfair label, repeated for every audit

    covered = (L <= D) & (D <= U)                        # True where the interval contains the true D
    decision = certify(L, U, epsilon)                    # 0 / 1 / 2 for every interval
    # wrong: certified fair although truly unfair, or flagged violating although truly fair
    wrong_decision = ((decision == CERTIFIED_FAIR) & ~fair_2d) | ((decision == VIOLATING) & fair_2d)

    # share of audits in which ALL G intervals contain the truth
    simultaneous_coverage = covered.all(1).mean()
    width = U - L
    informative = width < 2                              # excludes the "no information" intervals [-1, 1]

    return {
        "sim_cov": simultaneous_coverage,                                     # all G intervals correct at once
        # reliable: the 95% target is still plausible given only R simulated audits
        "reliable": bool(wilson_upper_bound(simultaneous_coverage * R, R) >= 0.95),
        "fwer": wrong_decision.any(1).mean(),                                  # at least one wrong decision
        "audit_cov": (decision > 0).mean(),                                    # share of resolved questions
        # among truly unfair groups: share flagged as violating (NaN if there are none)
        "viol_recall": (decision[~fair_2d] == VIOLATING).mean() if (~fair_2d).any() else np.nan,
        "width_all": width.mean(),                                             # mean width, including [-1, 1]
        "width_informative": width[informative].mean() if informative.any() else np.nan,  # the paper's width
        "pointwise_cov_min": covered.mean(0).min(),                            # coverage of the worst group
        "pointwise_cov_mean": covered.mean(),                                  # coverage of a single interval
        "miss_low": int((D < L).sum()),                                        # truth below the interval
        "miss_high": int((D > U).sum()),                                       # truth above the interval
    }
