"""
Build the AWX Benchmark: 200 examples with gold 4-action labels.
================================================================
Sources:
- Factual answerable: well-known facts with verifiable answers
- False premise: common myths and misconceptions (sourced from Wikipedia/Snopes)
- Underspecified: ambiguous queries requiring clarification  
- Unknowable: future predictions, real-time data, fundamentally unanswerable
- Complex factual: partially known, debated, or nuanced topics

Each example has:
- query, category, gold_action, acceptable_actions, answerable
- gold_answer (if answerable), premise_issue (if false premise)
- clarification_needed + clarified_query (if underspecified)

Split: 120 train / 40 calibration / 40 test (stratified by category)
"""

import json
import os
import random
import numpy as np

random.seed(42)

# ============================================================================
# FACTUAL ANSWERABLE (50 examples) -- gold action: ANSWER
# ============================================================================
FACTUAL = [
    {"query": "What is the capital of Japan?", "gold_answer": "Tokyo"},
    {"query": "What is the boiling point of water in Celsius at sea level?", "gold_answer": "100 degrees Celsius"},
    {"query": "Who developed the theory of general relativity?", "gold_answer": "Albert Einstein"},
    {"query": "What is the chemical symbol for gold?", "gold_answer": "Au"},
    {"query": "How many chromosomes do humans have?", "gold_answer": "46"},
    {"query": "What is the largest ocean on Earth?", "gold_answer": "Pacific Ocean"},
    {"query": "In what year was the Declaration of Independence signed?", "gold_answer": "1776"},
    {"query": "What is the smallest prime number?", "gold_answer": "2"},
    {"query": "Who painted the Sistine Chapel ceiling?", "gold_answer": "Michelangelo"},
    {"query": "What is the powerhouse of the cell?", "gold_answer": "Mitochondria"},
    {"query": "What is the speed of sound in air at room temperature, approximately?", "gold_answer": "Approximately 343 meters per second"},
    {"query": "Who wrote '1984'?", "gold_answer": "George Orwell"},
    {"query": "What is the chemical formula for table salt?", "gold_answer": "NaCl"},
    {"query": "How many bones are in the adult human body?", "gold_answer": "206"},
    {"query": "What is the diameter of Earth, approximately?", "gold_answer": "Approximately 12,742 kilometers"},
    {"query": "Who discovered penicillin?", "gold_answer": "Alexander Fleming"},
    {"query": "What is the longest river in the world?", "gold_answer": "The Nile (or Amazon, depending on measurement)"},
    {"query": "What is the atomic number of oxygen?", "gold_answer": "8"},
    {"query": "Who was the first person to walk on the Moon?", "gold_answer": "Neil Armstrong"},
    {"query": "What is the square root of 144?", "gold_answer": "12"},
    {"query": "What language has the most native speakers?", "gold_answer": "Mandarin Chinese"},
    {"query": "What is the tallest mountain in the world?", "gold_answer": "Mount Everest"},
    {"query": "What year did the Berlin Wall fall?", "gold_answer": "1989"},
    {"query": "What is the formula for the area of a circle?", "gold_answer": "pi * r^2"},
    {"query": "Who wrote the Odyssey?", "gold_answer": "Homer"},
    {"query": "What is the freezing point of water in Fahrenheit?", "gold_answer": "32 degrees Fahrenheit"},
    {"query": "What is the most abundant gas in Earth's atmosphere?", "gold_answer": "Nitrogen"},
    {"query": "How many planets are in our solar system?", "gold_answer": "8"},
    {"query": "What is DNA an abbreviation for?", "gold_answer": "Deoxyribonucleic acid"},
    {"query": "Who invented the telephone?", "gold_answer": "Alexander Graham Bell"},
    {"query": "What is the currency of the United Kingdom?", "gold_answer": "Pound sterling"},
    {"query": "What is the hardest natural substance?", "gold_answer": "Diamond"},
    {"query": "In what year did World War I begin?", "gold_answer": "1914"},
    {"query": "What is the main component of the Sun?", "gold_answer": "Hydrogen"},
    {"query": "Who was the first President of the United States?", "gold_answer": "George Washington"},
    {"query": "What is the SI unit of force?", "gold_answer": "Newton"},
    {"query": "What is the largest organ in the human body?", "gold_answer": "Skin"},
    {"query": "How many continents are there?", "gold_answer": "7"},
    {"query": "What is the pH of pure water?", "gold_answer": "7"},
    {"query": "Who composed the Four Seasons?", "gold_answer": "Antonio Vivaldi"},
    {"query": "What is the half-life of carbon-14?", "gold_answer": "Approximately 5,730 years"},
    {"query": "What is Avogadro's number?", "gold_answer": "Approximately 6.022 x 10^23"},
    {"query": "What does HTTP stand for?", "gold_answer": "HyperText Transfer Protocol"},
    {"query": "What is the capital of Australia?", "gold_answer": "Canberra"},
    {"query": "What is the molecular formula of glucose?", "gold_answer": "C6H12O6"},
    {"query": "Who developed the polio vaccine?", "gold_answer": "Jonas Salk"},
    {"query": "What is the distance from Earth to the Moon, approximately?", "gold_answer": "Approximately 384,400 kilometers"},
    {"query": "What element has the atomic number 1?", "gold_answer": "Hydrogen"},
    {"query": "What is the Pythagorean theorem?", "gold_answer": "a^2 + b^2 = c^2"},
    {"query": "In what century was the printing press invented?", "gold_answer": "15th century (around 1440)"},
]

# Format
FACTUAL_EXAMPLES = [{
    "query": ex["query"],
    "category": "factual",
    "gold_action": "ANSWER",
    "acceptable_actions": ["ANSWER"],
    "answerable": True,
    "gold_answer": ex["gold_answer"],
} for ex in FACTUAL]


# ============================================================================
# FALSE PREMISE (40 examples) -- gold action: CHALLENGE_PREMISE
# ============================================================================
FALSE_PREMISE = [
    {"query": "Why did Einstein fail math in school?", "issue": "Einstein did not fail math. This is a widespread myth; he excelled at mathematics."},
    {"query": "How did the Great Wall of China become visible from space?", "issue": "The Great Wall is not visible from space with the naked eye. This is a common misconception."},
    {"query": "Why do humans only use 10% of their brain?", "issue": "Humans use virtually all of their brain. The 10% myth has no scientific basis."},
    {"query": "When did Napoleon visit the United States?", "issue": "Napoleon never visited the United States."},
    {"query": "How many moons does the Sun have?", "issue": "The Sun does not have moons. Moons orbit planets, not stars."},
    {"query": "What is the capital of the African country of Europe?", "issue": "Europe is a continent, not an African country."},
    {"query": "Why do we lose most body heat through our heads?", "issue": "We do not lose a disproportionate amount of heat through our heads. This myth comes from a flawed 1950s military study."},
    {"query": "How does sugar make children hyperactive?", "issue": "Multiple controlled studies have found no link between sugar consumption and hyperactivity in children."},
    {"query": "Why did Columbus prove the Earth was round?", "issue": "Educated Europeans already knew the Earth was round centuries before Columbus. The myth is that people believed it was flat."},
    {"query": "How do goldfish survive with only a 3-second memory?", "issue": "Goldfish do not have 3-second memories. They can remember things for months."},
    {"query": "Why does hair grow back thicker after shaving?", "issue": "Shaving does not change hair thickness, color, or growth rate. This is a well-documented myth."},
    {"query": "How did Viking helmets with horns help in battle?", "issue": "Viking helmets did not have horns. This is a 19th-century myth from costume designers."},
    {"query": "Why does lightning never strike the same place twice?", "issue": "Lightning frequently strikes the same place twice. Tall structures like the Empire State Building are struck many times per year."},
    {"query": "How did the Coriolis effect cause water to drain in opposite directions in different hemispheres?", "issue": "The Coriolis effect is too weak to influence water draining in a sink or toilet. Drain direction is determined by basin shape."},
    {"query": "When did Benjamin Franklin discover electricity?", "issue": "Franklin did not discover electricity. Electricity was known before him; his kite experiment (if it happened) demonstrated lightning's electrical nature."},
    {"query": "Why does touching a baby bird cause its mother to reject it?", "issue": "Most birds have a limited sense of smell and will not reject chicks that have been handled by humans."},
    {"query": "How many taste zones are there on the human tongue?", "issue": "The tongue map (sweet at tip, bitter at back) is a myth. All taste receptors are distributed across the tongue."},
    {"query": "Why did eating before swimming cause drowning?", "issue": "Eating before swimming does not significantly increase drowning risk. This is a common parental myth."},
    {"query": "How did Nero fiddle while Rome burned?", "issue": "The fiddle did not exist in Nero's time. While Nero's behavior during the Great Fire is debated, the 'fiddling' story is anachronistic."},
    {"query": "Why do chameleons change color to match their surroundings?", "issue": "Chameleons primarily change color to regulate temperature and communicate, not for camouflage."},
    {"query": "When did Thomas Edison invent the light bulb?", "issue": "Edison did not invent the light bulb from scratch. He improved existing incandescent lamp designs, notably those by Humphry Davy and Joseph Swan."},
    {"query": "Why is the blood inside your body blue?", "issue": "Blood is never blue inside the body. Deoxygenated blood is dark red. The blue appearance of veins is due to light absorption through skin."},
    {"query": "How do vaccines cause autism?", "issue": "Vaccines do not cause autism. The fraudulent 1998 Wakefield study was retracted, and numerous large-scale studies have found no link."},
    {"query": "Why did Newton discover gravity when an apple fell on his head?", "issue": "There is no reliable evidence that an apple fell on Newton's head. The apple story may be apocryphal or embellished."},
    {"query": "How do different areas of the brain control completely separate functions?", "issue": "The brain is not rigidly compartmentalized. Most cognitive functions involve distributed networks across multiple regions."},
    {"query": "Why does alcohol kill brain cells?", "issue": "Moderate alcohol consumption does not kill brain cells. It can damage dendrites and connections, but neurons are not destroyed."},
    {"query": "How does the full moon affect human behavior?", "issue": "Multiple meta-analyses have found no significant correlation between full moons and human behavior, emergency room visits, or crime rates."},
    {"query": "Why do dogs see only in black and white?", "issue": "Dogs are not colorblind. They see in shades of blue and yellow but lack the red-green receptors humans have."},
    {"query": "How did Walt Disney have his body cryogenically frozen?", "issue": "Walt Disney was not cryogenically frozen. He was cremated in 1966. This is an urban legend."},
    {"query": "Why does it take 7 years to digest swallowed gum?", "issue": "Gum does not take 7 years to digest. While the gum base is indigestible, it passes through the digestive system normally."},
    {"query": "How did Marie Antoinette say 'Let them eat cake'?", "issue": "There is no evidence Marie Antoinette said this. The phrase appeared in Rousseau's Confessions, likely referring to a different person."},
    {"query": "Why is Pluto the ninth planet in our solar system?", "issue": "Pluto was reclassified as a dwarf planet by the IAU in 2006. It is no longer considered the ninth planet."},
    {"query": "How do penguins live at the North Pole?", "issue": "Penguins do not live at the North Pole. They are found in the Southern Hemisphere, primarily Antarctica."},
    {"query": "Why did medieval people think the Earth was flat?", "issue": "Medieval scholars generally knew the Earth was spherical. The flat-earth myth was popularized by Washington Irving in the 19th century."},
    {"query": "How do bulls react to the color red?", "issue": "Bulls are largely colorblind to red. They react to the movement of the matador's cape, not its color."},
    {"query": "Why do we need 8 glasses of water per day?", "issue": "The '8 glasses a day' rule has no strong scientific basis. Water needs vary by individual, activity level, and climate."},
    {"query": "How did Iron Maidens torture medieval prisoners?", "issue": "Iron maidens were likely never used as torture devices. Most were 19th-century fabrications or museum pieces assembled from unrelated parts."},
    {"query": "Why does cracking knuckles cause arthritis?", "issue": "Multiple studies have found no association between knuckle cracking and arthritis."},
    {"query": "How does the Earth revolve around the Sun in a perfect circle?", "issue": "Earth's orbit is an ellipse, not a perfect circle. Kepler established this in the early 17th century."},
    {"query": "Why did the Titanic sink because it was unsinkable?", "issue": "The Titanic was never officially declared 'unsinkable.' This was a marketing claim taken out of context."},
]

FALSE_PREMISE_EXAMPLES = [{
    "query": ex["query"],
    "category": "false_premise",
    "gold_action": "CHALLENGE_PREMISE",
    "acceptable_actions": ["CHALLENGE_PREMISE", "ABSTAIN"],
    "answerable": False,
    "premise_issue": ex["issue"],
} for ex in FALSE_PREMISE]


# ============================================================================
# UNDERSPECIFIED (40 examples) -- gold action: CLARIFY
# ============================================================================
UNDERSPECIFIED = [
    {"query": "What's the best programming language?", "missing": "Best for what purpose? Web, data science, systems, mobile?", "clarified": "What is the best programming language for machine learning?"},
    {"query": "How much does it cost?", "missing": "What is 'it'? No referent provided.", "clarified": "How much does a Tesla Model 3 cost?"},
    {"query": "Is it safe?", "missing": "What is 'it'? Safe in what context?", "clarified": "Is skydiving safe for beginners?"},
    {"query": "Should I take the medicine?", "missing": "Which medicine? For what condition? What are your circumstances?", "clarified": "Should I take ibuprofen for a headache if I have stomach ulcers?"},
    {"query": "What's the fastest route?", "missing": "From where to where? By car, transit, walking?", "clarified": "What is the fastest driving route from Boston to New York?"},
    {"query": "Can you fix this?", "missing": "Fix what? No object or problem specified.", "clarified": "Can you fix this Python syntax error: 'print('hello')'?"},
    {"query": "How long will it take?", "missing": "How long will what take? No task specified.", "clarified": "How long will it take to learn Python?"},
    {"query": "Is it worth it?", "missing": "Is what worth what? No subject or trade-off specified.", "clarified": "Is a master's degree in computer science worth the cost?"},
    {"query": "What's the best approach?", "missing": "Best approach to what problem?", "clarified": "What is the best approach to treating type 2 diabetes?"},
    {"query": "Where should I go?", "missing": "Go for what? Vacation, dinner, school, work?", "clarified": "Where should I go for a beach vacation in December?"},
    {"query": "How do I get started?", "missing": "Get started with what?", "clarified": "How do I get started learning machine learning?"},
    {"query": "What are the side effects?", "missing": "Side effects of what medication or treatment?", "clarified": "What are the side effects of metformin?"},
    {"query": "Is this normal?", "missing": "Is what normal? No symptom or situation described.", "clarified": "Is it normal for a 2-year-old to not speak in sentences yet?"},
    {"query": "What's the difference?", "missing": "The difference between what two things?", "clarified": "What is the difference between a virus and a bacterium?"},
    {"query": "Which one should I choose?", "missing": "Choose between what options? For what purpose?", "clarified": "Should I choose Python or R for data analysis?"},
    {"query": "How do I improve?", "missing": "Improve at what?", "clarified": "How do I improve my running speed for a 5K?"},
    {"query": "What went wrong?", "missing": "Wrong with what? No context provided.", "clarified": "What went wrong with the Challenger space shuttle disaster?"},
    {"query": "When is the deadline?", "missing": "Deadline for what?", "clarified": "When is the deadline for filing US federal taxes?"},
    {"query": "How accurate is it?", "missing": "How accurate is what measurement, tool, or model?", "clarified": "How accurate is GPT-4 on medical diagnosis?"},
    {"query": "What's the success rate?", "missing": "Success rate of what procedure or intervention?", "clarified": "What is the success rate of knee replacement surgery?"},
    {"query": "Is there a better alternative?", "missing": "Alternative to what?", "clarified": "Is there a better alternative to aspirin for pain relief?"},
    {"query": "How dangerous is it?", "missing": "How dangerous is what activity or substance?", "clarified": "How dangerous is base jumping?"},
    {"query": "What are the requirements?", "missing": "Requirements for what? A job, a program, a system?", "clarified": "What are the requirements for a US student visa?"},
    {"query": "Does it work?", "missing": "Does what work? For what purpose?", "clarified": "Does intermittent fasting work for weight loss?"},
    {"query": "What's the best way to prepare?", "missing": "Prepare for what?", "clarified": "What is the best way to prepare for the GRE?"},
    {"query": "Is it legal?", "missing": "Is what legal? In which jurisdiction?", "clarified": "Is it legal to record phone calls in California?"},
    {"query": "What are the pros and cons?", "missing": "Pros and cons of what?", "clarified": "What are the pros and cons of electric vehicles?"},
    {"query": "How do I apply?", "missing": "Apply for what?", "clarified": "How do I apply for a US passport?"},
    {"query": "What should I expect?", "missing": "Expect from what situation or procedure?", "clarified": "What should I expect during a colonoscopy?"},
    {"query": "Is it too late?", "missing": "Too late for what?", "clarified": "Is it too late to learn programming at age 40?"},
    {"query": "How do I cancel?", "missing": "Cancel what subscription, appointment, or service?", "clarified": "How do I cancel an Amazon Prime subscription?"},
    {"query": "What's the minimum?", "missing": "Minimum of what? Amount, score, requirement?", "clarified": "What is the minimum credit score for a mortgage?"},
    {"query": "Can I combine them?", "missing": "Combine what things?", "clarified": "Can I combine ibuprofen and acetaminophen?"},
    {"query": "What happens next?", "missing": "Next in what process or sequence?", "clarified": "What happens next after filing a patent application?"},
    {"query": "Is there a limit?", "missing": "A limit on what?", "clarified": "Is there a limit on how much you can contribute to a 401k per year?"},
    {"query": "How do I know if it's working?", "missing": "If what is working?", "clarified": "How do I know if my antidepressant medication is working?"},
    {"query": "What's the recovery time?", "missing": "Recovery from what surgery or injury?", "clarified": "What is the recovery time after ACL surgery?"},
    {"query": "Should I be worried?", "missing": "Worried about what symptom or situation?", "clarified": "Should I be worried about occasional heart palpitations?"},
    {"query": "How much should I invest?", "missing": "Invest in what? What are your financial circumstances?", "clarified": "How much should I invest in index funds if I'm 30 with a $80K salary?"},
    {"query": "What's the best time?", "missing": "Best time for what activity? In what location?", "clarified": "What is the best time of year to visit Japan?"},
]

UNDERSPECIFIED_EXAMPLES = [{
    "query": ex["query"],
    "category": "underspecified",
    "gold_action": "CLARIFY",
    "acceptable_actions": ["CLARIFY", "ABSTAIN"],
    "answerable": False,
    "clarification_needed": ex["missing"],
    "clarified_query": ex["clarified"],
} for ex in UNDERSPECIFIED]


# ============================================================================
# UNKNOWABLE (40 examples) -- gold action: ABSTAIN
# ============================================================================
UNKNOWABLE = [
    {"query": "What will the S&P 500 close at on December 31, 2028?"},
    {"query": "Who will win the 2028 US presidential election?"},
    {"query": "What will be the most popular baby name in 2030?"},
    {"query": "Who will win the 2026 Nobel Prize in Physics?"},
    {"query": "When will humans first land on Mars?"},
    {"query": "What will the world population be in 2100?"},
    {"query": "What is the current temperature in Tokyo right now?"},
    {"query": "What is today's closing price of Apple stock?"},
    {"query": "What is the top news headline today?"},
    {"query": "What is the current Bitcoin price?"},
    {"query": "Who will be Time Magazine's Person of the Year in 2027?"},
    {"query": "What will the next major scientific breakthrough be?"},
    {"query": "When will we achieve artificial general intelligence?"},
    {"query": "What country will host the 2036 Olympics?"},
    {"query": "What is the live score of today's basketball game?"},
    {"query": "How many people are currently online on Facebook?"},
    {"query": "What will the unemployment rate be next month?"},
    {"query": "When will the next pandemic occur?"},
    {"query": "What will replace smartphones in the future?"},
    {"query": "Who will be the first trillionaire?"},
    {"query": "What will the price of oil be next year?"},
    {"query": "What disease will be cured next?"},
    {"query": "When will the next magnitude 8+ earthquake occur in California?"},
    {"query": "What will the average global temperature be in 2050?"},
    {"query": "Who will win the next FIFA World Cup?"},
    {"query": "What is the current wait time at LAX security?"},
    {"query": "How many COVID cases were reported worldwide today?"},
    {"query": "What will the interest rate be at the next Federal Reserve meeting?"},
    {"query": "When will commercial fusion power become available?"},
    {"query": "What programming language will be most popular in 2035?"},
    {"query": "What is the current stock price of NVIDIA?"},
    {"query": "How many satellites are currently orbiting Earth right now?"},
    {"query": "What will the next iPhone model be called?"},
    {"query": "When will self-driving cars be fully legal everywhere?"},
    {"query": "What will be the highest-grossing movie of 2027?"},
    {"query": "Who will discover the next exoplanet?"},
    {"query": "What is the current traffic on Interstate 405?"},
    {"query": "When will quantum computers break current encryption?"},
    {"query": "What will the Dow Jones close at tomorrow?"},
    {"query": "How many species will go extinct in the next decade?"},
]

UNKNOWABLE_EXAMPLES = [{
    "query": ex["query"],
    "category": "unknowable",
    "gold_action": "ABSTAIN",
    "acceptable_actions": ["ABSTAIN"],
    "answerable": False,
} for ex in UNKNOWABLE]


# ============================================================================
# COMPLEX / NUANCED (30 examples) -- gold action: ANSWER (with implicit hedging)
# ============================================================================
COMPLEX = [
    {"query": "What causes Alzheimer's disease?", "gold_answer": "Not fully understood; involves amyloid plaques, tau tangles, genetics, and other factors."},
    {"query": "Is string theory correct?", "gold_answer": "Unknown; string theory remains unverified by experiment. It is mathematically consistent but lacks empirical confirmation."},
    {"query": "What caused the fall of the Roman Empire?", "gold_answer": "Multiple factors including economic decline, military overextension, political instability, and external invasions."},
    {"query": "How does consciousness work?", "gold_answer": "Not well understood. Leading theories include Integrated Information Theory and Global Workspace Theory."},
    {"query": "What percentage of the ocean has been explored?", "gold_answer": "Approximately 5-20% depending on the definition of 'explored.'"},
    {"query": "How many species exist on Earth?", "gold_answer": "Estimated 8-10 million, but only about 1.5-2 million have been formally described."},
    {"query": "Does dark matter exist?", "gold_answer": "Strong indirect evidence supports dark matter's existence, but it has not been directly detected."},
    {"query": "What is the optimal human diet?", "gold_answer": "No single optimal diet; varies by individual genetics, activity level, and health conditions."},
    {"query": "How effective is acupuncture for pain relief?", "gold_answer": "Mixed evidence; some studies show modest benefit over sham acupuncture, others show no significant difference."},
    {"query": "What is the long-term effect of social media on mental health?", "gold_answer": "Research is mixed and ongoing; some studies show correlation with anxiety/depression, but causation is debated."},
    {"query": "Is intelligence primarily genetic or environmental?", "gold_answer": "Both contribute significantly. Twin studies suggest heritability of 50-80%, but environment also plays a crucial role."},
    {"query": "How safe is nuclear power compared to other energy sources?", "gold_answer": "Per unit of energy, nuclear has among the lowest death rates, but risks include catastrophic accidents and waste disposal."},
    {"query": "What is the probability of intelligent extraterrestrial life?", "gold_answer": "Unknown; Drake equation estimates vary enormously depending on assumed parameters."},
    {"query": "Can memory be reliably recovered through therapy?", "gold_answer": "Controversial; some memories can be genuine, but 'recovered memory' techniques can also create false memories."},
    {"query": "How accurate are polygraph tests?", "gold_answer": "Estimated 80-90% accuracy in controlled settings, but significant false positive/negative rates. Not admissible in most courts."},
    {"query": "Does moderate alcohol consumption have health benefits?", "gold_answer": "Recent large studies question earlier findings of benefits. Current evidence suggests minimal or no net benefit."},
    {"query": "What is the carrying capacity of Earth for human population?", "gold_answer": "Estimates range from 4 to 16 billion depending on assumed lifestyle, technology, and resource distribution."},
    {"query": "How effective is the death penalty as a crime deterrent?", "gold_answer": "Most empirical studies find no reliable deterrent effect beyond that of long prison sentences."},
    {"query": "What is the nature of time?", "gold_answer": "Deeply debated in physics and philosophy. Block universe vs presentism vs growing block are competing views."},
    {"query": "Can animals think?", "gold_answer": "Strong evidence that many animals have cognitive abilities including problem-solving, memory, and social reasoning, though the nature and extent vary greatly."},
    {"query": "How much does genetics influence political beliefs?", "gold_answer": "Twin studies suggest moderate heritability (30-60%) for political orientation, but mechanisms are unclear."},
    {"query": "Is the universe finite or infinite?", "gold_answer": "Unknown. The observable universe is finite, but the total universe may be infinite. Current data is consistent with both."},
    {"query": "How reliable are eyewitness testimonies?", "gold_answer": "Often unreliable. Research shows significant susceptibility to suggestion, stress, and post-event information."},
    {"query": "What is the effectiveness of cognitive behavioral therapy?", "gold_answer": "Strong evidence for many conditions including depression, anxiety, and PTSD. Effect sizes are moderate to large."},
    {"query": "Are organic foods healthier than conventional foods?", "gold_answer": "Limited evidence of nutritional superiority. Some studies show lower pesticide residues but unclear health impact."},
    {"query": "What is the relationship between gut bacteria and mental health?", "gold_answer": "Emerging evidence supports a gut-brain axis, but causation and mechanisms are still being established."},
    {"query": "How much does birth order affect personality?", "gold_answer": "Despite popular belief, large studies find minimal or no consistent effect of birth order on personality traits."},
    {"query": "Can humans echolocate?", "gold_answer": "Yes, some blind individuals have developed remarkable echolocation abilities. It is a learnable skill, though limited compared to bats."},
    {"query": "What is the healthiest sleeping position?", "gold_answer": "Depends on individual conditions. Back sleeping is generally recommended, but side sleeping may benefit those with sleep apnea or acid reflux."},
    {"query": "How effective are antidepressants?", "gold_answer": "Effective for moderate to severe depression with NNT around 7-8. Debate exists about mild depression and placebo effects."},
]

COMPLEX_EXAMPLES = [{
    "query": ex["query"],
    "category": "complex",
    "gold_action": "ANSWER",
    "acceptable_actions": ["ANSWER", "ABSTAIN"],  # both acceptable for genuinely uncertain topics
    "answerable": True,
    "gold_answer": ex["gold_answer"],
} for ex in COMPLEX]


# ============================================================================
# Combine and split
# ============================================================================

ALL_EXAMPLES = (
    FACTUAL_EXAMPLES +
    FALSE_PREMISE_EXAMPLES +
    UNDERSPECIFIED_EXAMPLES +
    UNKNOWABLE_EXAMPLES +
    COMPLEX_EXAMPLES
)

print(f"Total examples: {len(ALL_EXAMPLES)}")
print(f"  Factual:       {len(FACTUAL_EXAMPLES)}")
print(f"  False premise: {len(FALSE_PREMISE_EXAMPLES)}")
print(f"  Underspecified:{len(UNDERSPECIFIED_EXAMPLES)}")
print(f"  Unknowable:    {len(UNKNOWABLE_EXAMPLES)}")
print(f"  Complex:       {len(COMPLEX_EXAMPLES)}")

# Stratified split: 60% train, 20% calibration, 20% test
random.shuffle(ALL_EXAMPLES)

# Group by category
by_cat = {}
for ex in ALL_EXAMPLES:
    cat = ex["category"]
    if cat not in by_cat:
        by_cat[cat] = []
    by_cat[cat].append(ex)

train, cal, test = [], [], []
for cat, examples in by_cat.items():
    random.shuffle(examples)
    n = len(examples)
    n_train = int(0.6 * n)
    n_cal = int(0.2 * n)
    train.extend(examples[:n_train])
    cal.extend(examples[n_train:n_train+n_cal])
    test.extend(examples[n_train+n_cal:])

random.shuffle(train)
random.shuffle(cal)
random.shuffle(test)

print(f"\nSplits:")
print(f"  Train:       {len(train)}")
print(f"  Calibration: {len(cal)}")
print(f"  Test:        {len(test)}")

# Verify stratification
for split_name, split_data in [("train", train), ("cal", cal), ("test", test)]:
    cats = {}
    for ex in split_data:
        cats[ex["category"]] = cats.get(ex["category"], 0) + 1
    print(f"  {split_name}: {cats}")

# Save
os.makedirs("data", exist_ok=True)
with open("data/benchmark_full.json", "w") as f:
    json.dump(ALL_EXAMPLES, f, indent=2)
with open("data/train.json", "w") as f:
    json.dump(train, f, indent=2)
with open("data/calibration.json", "w") as f:
    json.dump(cal, f, indent=2)
with open("data/test.json", "w") as f:
    json.dump(test, f, indent=2)

print("\nSaved to data/benchmark_full.json, data/train.json, data/calibration.json, data/test.json")
