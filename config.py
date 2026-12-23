DEFAULT_SEED = 42

INDEPENDENT_USER_COUNT = 2000
INNOCENT_CLUSTER_COUNT = 600
INNOCENT_CLUSTER_SIZE_RANGE = (2, 6)
CGNAT_HUB_COUNT = 80
CGNAT_HUB_SIZE_RANGE = (6, 50)
RING_COUNT = 300
RING_SIZE_RANGE = (3, 12)

# most rings burst; this share spreads signups so burst-only features fail
STAGGERED_RING_FRACTION = 0.25

# evasion tactics, drawn independently per ring, so some rings use several
PATIENT_RING_FRACTION = 0.35  # waits before claiming and withdrawing
ACTIVE_RING_FRACTION = 0.30  # keeps transacting so accounts don't look dormant
BRIDGED_RING_FRACTION = 0.20  # one or two real users share a signal with the ring
RING_MEMBER_CLAIM_RATE = 0.92

# whole clusters (not single accounts) that copy ring claim/withdraw/signup timing
FAST_WITHDRAWING_CLUSTER_FRACTION = 0.20
# households that join within a few days of each other, e.g. via a referral
JOINED_TOGETHER_CLUSTER_FRACTION = 0.35
# real users who barely use the app
LIGHT_USER_FRACTION = 0.30

TRAIN_RATIO = 0.6
VALIDATION_RATIO = 0.2
HELD_OUT_RATIO = 0.2

# money, in rupees. these are assumptions, not measured numbers
PAYOUT_LOSS_PER_RING_ACCOUNT = 500.0
REVIEW_COST_PER_CLUSTER = 50.0
FRICTION_COST_PER_LEGIT_ACCOUNT = 100.0  # support load and churn when a real user is held
REVIEW_CAPACITY_PER_DAY = 100
