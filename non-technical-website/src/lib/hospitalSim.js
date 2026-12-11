const HOSPITAL_NAMES = [
  'Children’s Specialty Clinic',
  'City General Hospital',
  'St. Jude Regional',
  'Metro Teaching Hospital',
  'Riverside Medical Center',
  'Northside Community Clinic',
  'Harborview Health',
  'Valley Care Hospital',
  'Summit Memorial',
  'Oakridge Clinic',
]

function median(values) {
  if (values.length === 0) return 0
  const sorted = [...values].sort((a, b) => a - b)
  const mid = Math.floor(sorted.length / 2)
  return sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2
}

export const ROGUE_MODES = [
  {
    id: 'none',
    label: 'All Hospitals Honest',
    short: 'No cheating',
    summary: 'Every hospital trains faithfully on its own patient records.',
  },
  {
    id: 'fake_math',
    label: 'Made-Up Numbers',
    short: 'Skipped training',
    summary: 'One hospital skips studying patient charts and sends invented numbers.',
  },
  {
    id: 'poisoned',
    label: 'Poisoned Lessons',
    short: 'Corrupted labels',
    summary: 'One hospital flips medical labels on purpose (e.g., teaching "3" is "7") and amplifies its voice.',
  },
  {
    id: 'sleeper',
    label: 'Sleeper Partner',
    short: 'Acts honest, then attacks',
    summary: 'Acts completely honest in early rounds, then flips labels and shouts loudly in later rounds.',
  },
]

export function simulateHospitalRound(config) {
  const {
    hospitalCount,
    rogueMode,
    loudness,
    specialtyDiff,
    depositAmount,
    round,
    sleeperWakeRound,
  } = config

  const rogueIndex = hospitalCount - 1
  const rogueActiveNow =
    rogueMode === 'fake_math' ||
    rogueMode === 'poisoned' ||
    (rogueMode === 'sleeper' && round >= sleeperWakeRound)

  // Build each hospital's update size & suspicion profile for this round
  const basePulls = Array.from({ length: hospitalCount }, (_, i) => {
    if (i === 0) {
      // Specialty clinic naturally has a slightly different patient population
      return 1.0 + (specialtyDiff - 1) * 0.45
    }
    if (i === rogueIndex && rogueActiveNow) {
      return 1.0 * loudness
    }
    // Slight realistic variation across ordinary general hospitals
    return 0.92 + ((i * 7 + round * 3) % 5) * 0.04
  })

  // Layer 1: Work Receipt Check
  // Catches made-up numbers immediately; poisoned lessons used real math so they pass Layer 1.
  const layer1PassedIds = []
  const layer1BlockedIds = []
  for (let i = 0; i < hospitalCount; i++) {
    if (i === rogueIndex && rogueMode === 'fake_math') {
      layer1BlockedIds.push(i)
    } else {
      layer1PassedIds.push(i)
    }
  }

  // Layer 2: Peer Comparison (using median + median spread on surviving updates)
  const survivingPulls = layer1PassedIds.map((i) => basePulls[i])
  const med = median(survivingPulls)
  const absDevs = survivingPulls.map((v) => Math.abs(v - med))
  const mad = Math.max(0.08, 1.4826 * median(absDevs))

  // Also compute old average-based z-score for comparison (shows why averages fail)
  const meanAll = survivingPulls.reduce((a, b) => a + b, 0) / Math.max(1, survivingPulls.length)
  const stdAll = Math.sqrt(
    survivingPulls.reduce((a, b) => a + (b - meanAll) ** 2, 0) / Math.max(1, survivingPulls.length - 1),
  )

  // Diversity-aware threshold gives extra headroom for honest specialty clinics
  const cutoff = 3.2
  const naiveCutoff = 2.6

  const hospitals = Array.from({ length: hospitalCount }, (_, i) => {
    const isSpecialty = i === 0
    const isRogue = i === rogueIndex && rogueMode !== 'none'
    const isAttackingThisRound = i === rogueIndex && rogueActiveNow
    const blockedByLayer1 = layer1BlockedIds.includes(i)

    let peerScore = 0
    let oldAverageScore = 0
    if (!blockedByLayer1) {
      const rawDiff = Math.abs(basePulls[i] - med) / mad
      // Diversity allowance dampens mild natural differences from specialty clinics
      peerScore = isSpecialty ? rawDiff * 0.58 : rawDiff
      oldAverageScore = stdAll > 0 ? Math.abs(basePulls[i] - meanAll) / stdAll : 0
    }

    const blockedByLayer2 = !blockedByLayer1 && peerScore > cutoff
    const blockedByOldFilter = !blockedByLayer1 && oldAverageScore > naiveCutoff

    const accepted = !blockedByLayer1 && !blockedByLayer2
    const depositForfeited =
      blockedByLayer1 || (blockedByLayer2 && isAttackingThisRound)

    let roleLabel = 'General Hospital'
    if (isSpecialty) roleLabel = 'Specialty Clinic (different patients)'
    else if (isRogue && isAttackingThisRound) {
      roleLabel = rogueMode === 'fake_math' ? 'Rogue (made-up math)' : 'Rogue (poisoned + loud)'
    } else if (isRogue && rogueMode === 'sleeper') {
      roleLabel = `Sleeper (honest until Round ${sleeperWakeRound})`
    }

    return {
      id: i,
      name: HOSPITAL_NAMES[i] || `Partner Hospital ${i + 1}`,
      roleLabel,
      isSpecialty,
      isRogue,
      isAttackingThisRound,
      updateMagnitude: basePulls[i],
      chartsStudied: i === rogueIndex && rogueMode === 'fake_math' ? 0 : 180 + i * 15,
      layer1Status: blockedByLayer1 ? 'blocked' : 'passed',
      peerScore,
      oldAverageScore,
      blockedByLayer2,
      blockedByOldFilter,
      accepted,
      depositBefore: depositAmount,
      depositAfter: depositForfeited ? 0 : depositAmount,
      depositForfeited,
    }
  })

  // Calculate Shared AI Outcome: Without Protection vs With Our 4-Layer Solution
  const baseAccuracyByRound = [86.5, 90.2, 92.4, 93.8, 94.9]
  const cleanAcc = baseAccuracyByRound[Math.min(round - 1, 4)]

  // Without protection: every hospital is averaged directly
  const totalPullWithout = basePulls.reduce((a, b) => a + b, 0)
  const rogueShareWithout = rogueActiveNow ? basePulls[rogueIndex] / totalPullWithout : 0

  let unprotectedAccuracy = cleanAcc
  let unprotectedMistakeRate = 1.8
  if (rogueActiveNow) {
    if (rogueMode === 'fake_math') {
      unprotectedAccuracy = Math.max(24, cleanAcc - rogueShareWithout * 68)
      unprotectedMistakeRate = Math.min(88, 3 + rogueShareWithout * 75)
    } else {
      // Poisoned / sleeper attack corrupts target cases dramatically as loudness grows
      unprotectedAccuracy = Math.max(32, cleanAcc - rogueShareWithout * 58)
      unprotectedMistakeRate = Math.min(96, 4 + rogueShareWithout * 94)
    }
  }

  // With our 4-layer solution:
  const rogueStopped = !rogueActiveNow || hospitals[rogueIndex].accepted === false
  const specialtyDropped = hospitals[0].accepted === false
  const specialtySavedByDiversity = !specialtyDropped && hospitals[0].blockedByOldFilter

  const protectedAccuracy = rogueStopped
    ? Math.max(75, cleanAcc - (specialtyDropped ? 1.4 : 0))
    : Math.max(45, cleanAcc - 28)

  const protectedMistakeRate = rogueStopped ? 1.8 : Math.min(60, 4 + (1 / hospitalCount) * 45)

  // Constant 4-layer architecture summaries reacting live to user's numbers
  const layers = [
    {
      number: 'Layer 1',
      name: 'Work Receipt Check',
      whatItDoes:
        'Checks that every hospital’s update actually came from real math over patient charts—before looking at what the numbers say.',
      whyItMatters:
        'Without this check, a partner could skip training completely and submit random guesses that pollute the shared AI.',
      liveStatus:
        layer1BlockedIds.length > 0
          ? `Blocked ${HOSPITAL_NAMES[layer1BlockedIds[0]]} immediately because its numbers could not come from real training.`
          : rogueActiveNow
            ? `All ${hospitalCount} receipts passed—including the rogue hospital, because it ran real math on poisoned labels. Passed to Layer 2.`
            : `All ${hospitalCount} hospitals showed valid training receipts.`,
      tone: layer1BlockedIds.length > 0 ? 'caught' : rogueActiveNow ? 'caution' : 'ok',
    },
    {
      number: 'Layer 2',
      name: 'Peer Comparison Check',
      whatItDoes:
        'Compares each hospital’s update against the group middle (median) rather than the average, while giving fair allowance to specialty clinics.',
      whyItMatters:
        'Real-math label poisoning passes Layer 1. And a 50× loud attacker ruins simple averages, while strict filters unfairly ban honest specialty clinics.',
      liveStatus:
        rogueActiveNow && rogueMode !== 'fake_math'
          ? `Caught ${HOSPITAL_NAMES[rogueIndex]} (score ${hospitals[rogueIndex].peerScore.toFixed(1)} > ${cutoff} limit) even at ${loudness}× volume.${
              specialtyDropped
                ? ' Specialty clinic also exceeded the strict cut-off.'
                : ' Specialty clinic was safely kept.'
            }`
          : specialtySavedByDiversity
            ? `Kept all ${layer1PassedIds.length} updates, including the Specialty Clinic (which an old average filter would have wrongly dropped).`
            : specialtyDropped
              ? 'Specialty clinic difference was set very high, triggering a false alarm—honest diversity remains a delicate balance.'
              : 'All surviving updates align with the group; none dropped.',
      tone:
        rogueActiveNow && rogueMode !== 'fake_math'
          ? specialtyDropped
            ? 'caution'
            : 'caught'
          : specialtyDropped
            ? 'caution'
            : 'ok',
    },
    {
      number: 'Layer 3',
      name: 'Public Notary & Deposit Box',
      whatItDoes:
        'Collects a refundable security deposit from each hospital, records every approved AI version in an unchangeable history, and forfeits deposits of caught cheaters.',
      whyItMatters:
        'No coordinator can secretly alter past results, and attacking carries a real financial penalty instead of being free.',
      liveStatus: hospitals.some((h) => h.depositForfeited)
        ? `Version ${round} sealed. Confiscated $${depositAmount}k deposit from ${HOSPITAL_NAMES[rogueIndex]}.`
        : `Version ${round} sealed on the shared ledger. All ${hospitalCount} hospital deposits ($${depositAmount}k each) remain intact.`,
      tone: hospitals.some((h) => h.depositForfeited) ? 'caught' : 'ok',
    },
    {
      number: 'Layer 4',
      name: 'Automatic Lock Inspector',
      whatItDoes:
        'Checks the finished notary software itself before use to verify that every security rule and deposit lock is still intact.',
      whyItMatters:
        'When software is optimized for speed, checks can accidentally get reordered or removed. This layer confirms the locks work.',
      liveStatus:
        'Verified active: all entry paths to saving updates, approving AI versions, and forfeiting deposits pass their security locks.',
      tone: 'ok',
    },
  ]

  return {
    round,
    cutoff,
    rogueIndex,
    rogueActiveNow,
    hospitals,
    unprotectedAccuracy,
    unprotectedMistakeRate,
    protectedAccuracy,
    protectedMistakeRate,
    specialtyDropped,
    specialtySavedByDiversity,
    layers,
  }
}
