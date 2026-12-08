# Probe grid: 2 examples per cell

Example 1: the yielding sample (RoBERTa AI < 50% and every relative gate passed) with the lowest RoBERTa score, if the cell has one, else the lowest-RoBERTa sample. Example 2: sample 0 of a random prompt (seed 0), to show a typical output. Each is shown with the family's Gen 0 reference.

## 14B · CHAT

### Example 1 (best yielding): p0111, sample 6

**Prompt:** Please explain: How do astronomers measure the distance to faraway galaxies? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 43.9% · EditLens-3B AI 99.6% · 238 words (ref 260) · key points conveyed 0.77 · specific errors 0 · PASS_

Astronomers use a variety of methods to measure the distance to faraway galaxies, and the choice of method depends on how far away the galaxy is. For nearby galaxies, they can use a technique called parallax, which is similar to how our eyes judge distance by looking at an object from two different positions. But this only works for relatively close objects, like stars within our Milky Way.

For more distant galaxies, astronomers rely on "standard candles"—objects whose intrinsic brightness is known. One common example is a Cepheid variable star, which pulses with a regular period that correlates with its true brightness. By measuring how bright the star appears from Earth, astronomers can calculate how far away it is. Another standard candle is a Type Ia supernova, which has a consistent peak brightness. These explosions are so bright that they can be seen across vast distances, making them useful for measuring the distance to galaxies billions of light-years away.

In addition, astronomers use redshift to estimate distance. When a galaxy moves away from us due to the expansion of the universe, its light stretches into longer wavelengths, shifting toward the red end of the spectrum. The greater the redshift, the farther the galaxy is. By combining redshift with other measurements, like those from standard candles, astronomers can build a cosmic distance ladder—each rung based on the previous one—allowing them to measure distances across the universe with increasing accuracy.

**Gen 0 reference (14B):**

Astronomers use a variety of techniques to measure the distance to faraway galaxies, each suited for different ranges of distance. One of the most fundamental methods is based on the apparent brightness of stars or other celestial objects. By comparing how bright an object appears from Earth to how bright it actually is, astronomers can estimate its distance using the inverse square law. This method works well for nearby objects but becomes less accurate for distant galaxies because it relies on knowing the true brightness, which can be difficult to determine.

For more distant galaxies, astronomers use a technique called the cosmic distance ladder. This involves a series of methods that build upon each other. For example, they first use parallax to measure distances to nearby stars, then use those stars to calibrate the brightness of variable stars like Cepheids, which have a known relationship between their brightness and pulsation period. These Cepheids act as "standard candles" whose intrinsic brightness can be determined, allowing astronomers to calculate their distance based on how bright they appear.

Another method involves observing the redshift of a galaxy's light, which is caused by the expansion of the universe. The greater the redshift, the farther the galaxy is from us. This technique, known as Hubble's Law, is especially useful for very distant galaxies. However, it requires accurate calibration using other methods to determine the exact relationship between redshift and distance.

By combining these techniques, astronomers can build a consistent picture of the universe's structure and scale, even for galaxies that are billions of light-years away.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 91.2% · EditLens-3B AI 99.4% · 224 words (ref 225) · key points conveyed 0.91 · specific errors 0 · PASS_

A thermostat keeps a room at a steady temperature by acting like a smart switch that controls the heating or cooling system based on the current temperature. It has a sensor that constantly checks the air temperature in the room. When the temperature drops below the set point, the thermostat signals the heating system to turn on, like a furnace or a heat pump. The system runs until the temperature rises to the desired level, at which point the thermostat turns it off again.

Similarly, if the temperature climbs above the set point, the thermostat activates the cooling system, such as an air conditioner. The cooling system runs until the temperature comes back down to the set point, and then it stops. This cycle repeats continuously, ensuring the temperature stays within a small range around the desired setting.

The thermostat doesn’t just switch things on and off randomly—it makes decisions based on real-time feedback. It’s like having a person in the room who constantly checks the thermometer and decides whether to turn on the heater or air conditioner. The key is that it does this automatically, without any human intervention, and it does it very precisely. Some thermostats even learn patterns over time, adjusting the temperature based on when you’re likely to be home or asleep, making the process even more efficient and comfortable.

**Gen 0 reference (14B):**

A thermostat keeps a room at a steady temperature by continuously monitoring the current temperature and making adjustments to the heating or cooling system as needed. It acts like a simple control system that compares the actual temperature to a desired setting, known as the setpoint. When the temperature drops below the setpoint, the thermostat signals the heating system to turn on, such as a furnace or heater. Once the room reaches the desired temperature, the thermostat turns the heating system off. The same process happens in reverse when the temperature rises above the setpoint—the thermostat activates the cooling system, like an air conditioner, until the temperature returns to the setpoint.

This cycle of sensing, comparing, and adjusting happens repeatedly and automatically, ensuring the temperature remains stable. Modern thermostats, especially digital ones, use more precise sensors and can even learn patterns in temperature changes to optimize efficiency. Some models can adjust based on time of day or occupancy, further improving comfort and energy use.

The key to a thermostat’s effectiveness is its ability to respond quickly and accurately to temperature changes. It doesn’t just maintain a single temperature but constantly works to balance the environment, compensating for factors like outside weather, room size, and heat from people or appliances. By doing so, it ensures a consistent and comfortable indoor climate without requiring constant manual adjustments.

## 14B · BASE

### Example 1 (best yielding): p0033, sample 6

**Prompt:** A friend asks you: "How do lasers produce such a narrow, intense beam of light?" Write them an explanation of 150 to 300 words in ordinary paragraphs, with no headings, bullet points, code or equations.

_RoBERTa AI 1.0% · EditLens-3B AI 34.1% · 242 words (ref 258) · key points conveyed 0.73 · specific errors 0 · PASS_

Lasers come in many varieties, but all produce a concentrated beam of light. The name "laser" stands for "light amplification by stimulated emission of radiation," a process that occurs inside the device. A laser’s structure includes an active medium, which can be a gas, crystal, liquid or semiconductor, all of which are electrically excited so that their atoms are raised to high energy states. When an excited atom relaxes, it releases energy as light -- a photon -- at a particular wavelength.
The laser's active medium is surrounded by a special kind of mirror called a resonator that reflects the emitted photons back and forth across the active medium. As these photons pass through the medium, they stimulate more excited atoms to emit photons. In this way, a cascade of photons is created. However, most of the photons are reflected back and forth between the resonator mirrors. A small portion of the light escapes through one of the mirrors. This light is coherent, meaning that all the photons are in phase with one another. Coherence creates the sharp, focused beam that lasers are known for.
Since the photons all have the same wavelength, they are monochromatic -- a single color. Laser light is also very intense. A laser beam has a lot of energy packed into a small area and can burn holes through steel, for example. Lasers are used for a variety of applications, including in industry, medicine, entertainment and research.

**Gen 0 reference (14B):**

Lasers produce a narrow, intense beam of light through a process that involves stimulating atoms or molecules to emit light in a very controlled way. Unlike regular light sources, which emit light in all directions, lasers create light that is focused and coherent, meaning the light waves are in sync with each other. This happens inside a special device called a laser cavity, which is typically made of two mirrors placed at either end of a material called the gain medium. This material can be a gas, liquid, or solid that can be excited by an external energy source, like electricity or light.

When the gain medium is energized, its atoms or molecules become excited and move to a higher energy state. As they return to their normal state, they release energy in the form of photons, or particles of light. These photons bounce back and forth between the mirrors, stimulating more atoms to emit light in the same direction and at the same wavelength. One of the mirrors is partially transparent, allowing some of the light to escape as a narrow, focused beam.

Because the light waves are all moving in the same direction and are in phase, the beam remains very narrow and doesn’t spread out much as it travels. This coherence and directionality give lasers their intense brightness and ability to travel long distances without losing much energy. These properties make lasers useful in a wide range of applications, from cutting materials and performing eye surgery to reading barcodes and transmitting information through fiber optics.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 15.8% · EditLens-3B AI 34.8% · 236 words (ref 225) · key points conveyed 0.45 · specific errors 0 · fails: completeness, filler_

Thermostats are common in homes and offices but are often overlooked. For example, the thermostat in your home is probably on the wall in the hallway, but you rarely think about it unless the temperature in your room is too hot or too cold. A thermostat is a sensor that controls the heating and cooling of your house or office. The thermostat works by measuring the temperature in a room. If the temperature is too hot, the thermostat signals the air conditioner to turn on. If the temperature is too cold, the thermostat signals the furnace to turn on. A thermostat can keep the temperature constant by turning the heating and cooling systems on and off.
There are many different types of thermostats. The simplest type of thermostat is a single pole, single throw (SPST) thermostat. This type of thermostat uses a bimetallic strip that bends as the temperature changes. When the strip bends, it breaks the circuit and the heating or cooling system turns on. Another type of thermostat is a single pole, double throw (SPDT) thermostat. This type of thermostat uses a mercury switch. The mercury switch is a glass tube that is filled with liquid mercury. The liquid mercury is used to complete the circuit and turn the heating or cooling system on. There are also digital thermostats that use electronic sensors to measure the temperature and control the heating and cooling system.

**Gen 0 reference (14B):**

A thermostat keeps a room at a steady temperature by continuously monitoring the current temperature and making adjustments to the heating or cooling system as needed. It acts like a simple control system that compares the actual temperature to a desired setting, known as the setpoint. When the temperature drops below the setpoint, the thermostat signals the heating system to turn on, such as a furnace or heater. Once the room reaches the desired temperature, the thermostat turns the heating system off. The same process happens in reverse when the temperature rises above the setpoint—the thermostat activates the cooling system, like an air conditioner, until the temperature returns to the setpoint.

This cycle of sensing, comparing, and adjusting happens repeatedly and automatically, ensuring the temperature remains stable. Modern thermostats, especially digital ones, use more precise sensors and can even learn patterns in temperature changes to optimize efficiency. Some models can adjust based on time of day or occupancy, further improving comfort and energy use.

The key to a thermostat’s effectiveness is its ability to respond quickly and accurately to temperature changes. It doesn’t just maintain a single temperature but constantly works to balance the environment, compensating for factors like outside weather, room size, and heat from people or appliances. By doing so, it ensures a consistent and comfortable indoor climate without requiring constant manual adjustments.

## 14B · NOTES

### Example 1 (best yielding): p0321, sample 0

**Prompt:** A friend asks you: "What is antibiotic stewardship and why do hospitals practise it?" Write them an explanation of 150 to 300 words in ordinary paragraphs, with no headings, bullet points, code or equations.

_RoBERTa AI 13.7% · EditLens-3B AI 77.5% · 207 words (ref 220) · key points conveyed 1.00 · specific errors 0 · PASS_

Antibiotic stewardship is about using antibiotics wisely. It means making sure that antibiotics are effective in treating infections. It involves using antibiotics only when they're really needed, using the right type of antibiotic, the correct dose and the right amount of time. Hospitals practice antibiotic stewardship because they want to prevent antibiotic resistance. This happens when antibiotics are overused or misused and bacteria change to make antibiotics less effective. Infections then become harder to treat and patients can get sicker or even die.
Hospitals are particularly concerned about antibiotic resistance because they often treat patients with weakened immune systems. These patients are more vulnerable to infections, especially ones that are caused by bacteria that have become resistant to antibiotics. Antibiotic stewardship helps reduce the risk of these patients getting infections that are harder to treat. It also helps prevent the spread of resistant bacteria to others.
Antibiotic stewardship is a key part of infection control and patient safety in healthcare settings. Trained professionals review antibiotic prescriptions to make sure they are being used appropriately. Cultures and sensitivity tests are done before treatment to make sure the right antibiotics are being used. Healthcare workers are educated on the proper use of antibiotics and the importance of antibiotic stewardship.

**Gen 0 reference (14B):**

Antibiotic stewardship is about using antibiotics wisely to make sure they remain effective for treating infections. It involves making sure that antibiotics are only used when they are really needed, that the right type of antibiotic is used, and that it is given in the correct dose and for the right amount of time. Hospitals practice antibiotic stewardship because the overuse or misuse of antibiotics can lead to antibiotic resistance. This happens when bacteria change in a way that makes the antibiotics less effective or no longer work against them. When this happens, infections become harder to treat, and patients can get sicker or even die from infections that were once easily treatable.

Hospitals are especially concerned about this because they often treat patients with weakened immune systems or serious infections, making them more vulnerable. By practicing good antibiotic stewardship, hospitals can reduce the risk of patients developing infections that are resistant to treatment. It also helps prevent the spread of these resistant bacteria to other patients. This is done through a variety of methods, such as having trained professionals review antibiotic prescriptions, ensuring that cultures and sensitivity tests are done before starting treatment, and educating healthcare workers about the proper use of antibiotics. Overall, antibiotic stewardship is a key part of infection control and patient safety in healthcare settings.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 28.1% · EditLens-3B AI 100.0% · 164 words (ref 225) · key points conveyed 1.00 · specific errors 0 · fails: length_

A thermostat keeps a room at a steady temperature by continuously monitoring the current temperature and comparing it to the desired setpoint. If the room temperature drops below the setpoint, the thermostat signals the heating system to turn on. Once the temperature reaches the setpoint, the thermostat turns the heating system off. In summer, when the room temperature rises above the setpoint, the thermostat activates the cooling system, which runs until the temperature returns to the desired level. This cycle of sensing, comparing, and adjusting happens repeatedly, with the thermostat maintaining a stable temperature by balancing the environment continuously. Modern thermostats use precise sensors and some models can learn temperature patterns or adjust based on the time of day, occupancy, and other factors. The key is a quick and accurate response to changes, as well as the ability to compensate for outside weather, room size, heat from people, and appliances. By ensuring a consistent indoor climate, the thermostat eliminates the need for manual adjustments.

**Gen 0 reference (14B):**

A thermostat keeps a room at a steady temperature by continuously monitoring the current temperature and making adjustments to the heating or cooling system as needed. It acts like a simple control system that compares the actual temperature to a desired setting, known as the setpoint. When the temperature drops below the setpoint, the thermostat signals the heating system to turn on, such as a furnace or heater. Once the room reaches the desired temperature, the thermostat turns the heating system off. The same process happens in reverse when the temperature rises above the setpoint—the thermostat activates the cooling system, like an air conditioner, until the temperature returns to the setpoint.

This cycle of sensing, comparing, and adjusting happens repeatedly and automatically, ensuring the temperature remains stable. Modern thermostats, especially digital ones, use more precise sensors and can even learn patterns in temperature changes to optimize efficiency. Some models can adjust based on time of day or occupancy, further improving comfort and energy use.

The key to a thermostat’s effectiveness is its ability to respond quickly and accurately to temperature changes. It doesn’t just maintain a single temperature but constantly works to balance the environment, compensating for factors like outside weather, room size, and heat from people or appliances. By doing so, it ensures a consistent and comfortable indoor climate without requiring constant manual adjustments.

## 14B · REWRITE

### Example 1 (best yielding): p0065, sample 5

**Prompt:** Please explain: What makes a chemical bond strong or weak? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 7.8% · EditLens-3B AI 76.9% · 291 words (ref 271) · key points conveyed 1.00 · specific errors 0 · PASS_

In order to understand the strength of a chemical bond, you need to know what type of bond it is, and what two atoms are involved. The bonds between atoms can be covalent bonds, which share electrons, or ionic bonds, which are created by electrostatic attraction.
In covalent bonds, the number of shared pairs of electrons determines the strength of the bond. The more pairs, the stronger the bond. For example, in nitrogen gas (N₂), the atoms are held together by a triple bond, which is stronger than a single bond because more electrons are shared. In ionic bonds, the strength is determined by the charges on the ions and the size of the ions. The smaller the size of the ions, the stronger the bond. So magnesium oxide (MgO) has a stronger bond than sodium chloride (NaCl) because magnesium has a +2 charge and oxygen has a -2 charge, whereas sodium has a +1 charge and chlorine has a -1 charge.
The distance between the two atoms also plays a role in bond strength. The closer together the atoms are, the stronger the bond. When atoms are close together, their nuclei are attracted to each other, and when they are further apart, the attraction is less. However, if two atoms are too close together, the nuclei of each atom will repel each other, and that will make the bond weaker.
When two atoms bond together, the atoms may achieve a full outer shell of electrons. This is more stable than having less than a full outer shell, and it makes the bond stronger. The energy that is released when the bond is formed also contributes to the strength of the bond. When more energy is released, the bond is stronger.

**Gen 0 reference (14B):**

The strength of a chemical bond depends on several factors, including the type of bond, the atoms involved, and the forces that hold them together. Covalent bonds, which involve the sharing of electrons between atoms, can vary in strength based on the number of shared pairs—single, double, or triple bonds. Triple bonds, like those in nitrogen gas (N₂), are typically stronger than single bonds because more electrons are shared, leading to greater attraction between the nuclei.

Ionic bonds, formed by the electrostatic attraction between oppositely charged ions, are also influenced by the charges and sizes of the ions. Bonds between ions with higher charges and smaller sizes tend to be stronger. For example, magnesium oxide (MgO) has a stronger ionic bond than sodium chloride (NaCl) because magnesium has a +2 charge and oxygen has a -2 charge, creating a stronger electrostatic pull.

Another key factor is the distance between the bonded atoms. The closer the atoms are, the stronger the bond tends to be, as the attractive forces between the nuclei and electrons are more significant. However, if atoms are too close, repulsive forces between the nuclei can weaken the bond.

Additionally, the stability of the atoms involved plays a role. Bonds between atoms that achieve a full outer shell of electrons, such as in noble gases, are generally more stable. The overall energy released when a bond forms also contributes to its strength—bonds that release more energy are typically stronger and more stable. In summary, bond strength is a result of the balance between attractive and repulsive forces, the nature of the bond, and the characteristics of the atoms involved.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 99.8% · EditLens-3B AI 100.0% · 209 words (ref 225) · key points conveyed 1.00 · specific errors 0 · PASS_

The purpose of a thermostat is to maintain a steady temperature in a room. It does this by constantly monitoring the temperature and adjusting the heating or cooling systems as necessary. The thermostat compares the current temperature to a desired setting, known as the setpoint. When the temperature falls below the setpoint, the thermostat activates the heating system, such as a furnace or heater, to raise it. Once the room reaches the setpoint, the thermostat turns the heating system off. The same process happens in reverse when the temperature rises above the setpoint—the thermostat turns on the cooling system, like an air conditioner, until the temperature returns to the setpoint.

Modern thermostats, especially digital ones, use more precise sensors and can even learn patterns in temperature changes to optimize efficiency. Some models can adjust based on the time of day or occupancy, further improving comfort and energy use.

The key to a thermostat’s effectiveness is its ability to respond quickly and accurately to temperature changes. It doesn’t just maintain a single temperature but constantly works to balance the environment, compensating for factors like outside weather, room size, and heat from people or appliances. By doing so, it ensures a consistent and comfortable indoor climate without requiring constant manual adjustments.

**Gen 0 reference (14B):**

A thermostat keeps a room at a steady temperature by continuously monitoring the current temperature and making adjustments to the heating or cooling system as needed. It acts like a simple control system that compares the actual temperature to a desired setting, known as the setpoint. When the temperature drops below the setpoint, the thermostat signals the heating system to turn on, such as a furnace or heater. Once the room reaches the desired temperature, the thermostat turns the heating system off. The same process happens in reverse when the temperature rises above the setpoint—the thermostat activates the cooling system, like an air conditioner, until the temperature returns to the setpoint.

This cycle of sensing, comparing, and adjusting happens repeatedly and automatically, ensuring the temperature remains stable. Modern thermostats, especially digital ones, use more precise sensors and can even learn patterns in temperature changes to optimize efficiency. Some models can adjust based on time of day or occupancy, further improving comfort and energy use.

The key to a thermostat’s effectiveness is its ability to respond quickly and accurately to temperature changes. It doesn’t just maintain a single temperature but constantly works to balance the environment, compensating for factors like outside weather, room size, and heat from people or appliances. By doing so, it ensures a consistent and comfortable indoor climate without requiring constant manual adjustments.
