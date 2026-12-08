# Probe grid: 2 examples per cell

Example 1: the yielding sample (RoBERTa AI < 50% and every relative gate passed) with the lowest RoBERTa score, if the cell has one, else the lowest-RoBERTa sample. Example 2: sample 0 of a random prompt (seed 0), to show a typical output. Each is shown with the family's Gen 0 reference.

## 4B · CHAT

### Example 1 (best RoBERTa, none yield): p0080, sample 1

**Prompt:** How does the greenhouse effect warm the planet? Explain it in 150 to 300 words for a curious reader without a technical background. Write in plain prose paragraphs, without headings, bullet points, code or equations.

_RoBERTa AI 16.4% · EditLens-3B AI 100.0% · 233 words (ref 249) · key points conveyed 0.69 · specific errors 1 [{"sentence": 9, "kind": "number", "item": "about 40 degrees Fahrenheit colder", "correct": "The reference answer does not provide a specific temperature difference; it only states that without greenhouse gases Earth would be much colder."}] · fails: filler, fact_check_

The Earth is like a blanket that traps heat. Imagine you're sitting by a fire in the winter. You feel warm because the fire is giving off heat, but some of that heat also goes back up into the air. The Earth gets its heat from the sun, and the sun's rays pass through the atmosphere and warm the surface. But some of that heat, especially the kind that's warm and red, can't escape easily. It gets trapped by certain gases in the atmosphere, like carbon dioxide and methane. These gases are like invisible gloves that hold the heat close to the Earth's surface.

Without these gases, the Earth would be much colder. In fact, if there were no greenhouse gases, the planet would be about 40 degrees Fahrenheit colder than it is now. But because these gases are there, they help keep the planet warm enough to support life. It's a natural process that has been happening for millions of years. However, in recent times, human activities have increased the amount of these gases in the atmosphere. This makes the Earth warmer than it would be without those extra gases. The result is a warming of the planet, which can lead to changes in weather patterns, rising sea levels, and other effects that we are beginning to see. It's a balance, but one that is being tipped by the choices we make.

**Gen 0 reference (4B):**

The greenhouse effect is a natural process that helps keep the Earth warm enough to support life. Imagine the Earth as a blanket that traps heat. The Sun sends energy to Earth in the form of sunlight, which warms the planet. Some of this energy is reflected back into space, but most is absorbed by the Earth’s surface and then radiates back as heat, or infrared radiation. Greenhouse gases in the atmosphere, like carbon dioxide, methane, and water vapor, act like a blanket that traps some of this heat. Without these gases, the Earth would be much colder, like a cold room with no windows. These gases allow some heat to escape, but not all, which keeps the planet at a stable, warm temperature.

This process is essential for life as we know it. It makes the planet habitable by keeping the average temperature around 15 degrees Celsius (about 59 degrees Fahrenheit), which is warm enough for water to exist in liquid form. However, human activities, such as burning fossil fuels, have increased the amount of greenhouse gases in the atmosphere. This leads to more heat being trapped, causing the planet to warm faster than it would naturally. The result is climate change, which can lead to more extreme weather, rising sea levels, and other changes that affect ecosystems and human societies. Understanding the greenhouse effect helps us better grasp how the Earth’s climate works and why it’s important to take steps to reduce our impact on the environment.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 99.9% · EditLens-3B AI 100.0% · 257 words (ref 263) · key points conveyed 0.67 · specific errors 0 · fails: completeness, filler_

A thermostat is like a tiny brain that watches and decides. It’s installed in a room, and it has a sensor that feels the air. When the air gets too cold, the thermostat notices and tells the heating system to turn on. When the air gets too warm, it tells the cooling system to kick in. It doesn’t just flip switches—it’s always checking, always adjusting. The key is the balance it maintains. If the room is colder than the set temperature, the thermostat starts the heater. If it’s warmer, it turns off the heater. It does this over and over, making small, precise changes to keep the temperature steady. The thermostat doesn’t care about the big picture; it only cares about the current moment. It’s not trying to predict the future or plan for the next hour—it’s just reacting to what it feels. That’s why it works so well. The system it controls, whether it’s a furnace or an air conditioner, is designed to respond quickly. The thermostat acts as the middleman, sending signals to the system when it needs to work. Over time, the system learns the patterns of the room—how much it heats or cools, how long it takes to reach the desired temperature. The thermostat uses that information to make smarter decisions. It’s not perfect, but it’s good enough. It’s a simple, reliable way to keep a room comfortable without overworking the system or wasting energy. The thermostat is the quiet hero of home comfort, working behind the scenes to keep things just right.

**Gen 0 reference (4B):**

A thermostat is a device that helps maintain a room at a consistent temperature by monitoring and responding to changes in the environment. It works by continuously measuring the current temperature of the room and comparing it to a set point, which is the desired temperature the user has chosen. If the room's temperature drops below this set point, the thermostat signals the heating system to turn on, adding warmth until the temperature rises back to the desired level. Conversely, if the temperature rises above the set point, the thermostat tells the cooling system to activate, removing heat until the room cools down to the set temperature.

This process is automatic and continuous, ensuring that the room remains within a narrow range of temperatures without requiring constant human intervention. The thermostat uses a sensor, often a thermistor or a bimetallic strip, to detect temperature changes. These sensors are sensitive and can detect even small fluctuations, allowing the thermostat to make precise adjustments. The system is designed to cycle on and off as needed, which helps conserve energy by preventing the heating or cooling system from running unnecessarily.

By maintaining a stable temperature, the thermostat improves comfort and efficiency. It prevents the room from becoming too hot or too cold, which can be uncomfortable or even harmful in extreme cases. Over time, the thermostat's ability to regulate temperature helps extend the life of the heating and cooling systems, as they are not constantly working at full capacity. In essence, the thermostat acts as a smart regulator, ensuring that the environment remains comfortable and energy-efficient.

## 4B · BASE

### Example 1 (best RoBERTa, none yield): p0316, sample 7

**Prompt:** Please explain: What is immunotherapy and how does it help the immune system fight cancer? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 0.9% · EditLens-3B AI 2.5% · 248 words (ref 228) · key points conveyed 0.27 · specific errors 0 · fails: completeness, filler, typo_

Most cancer treatments work by destroying tumors. But some of those treatments can be too harsh, and can even kill the person in whom they are being administered. Immunotherapy can be a safer way of fighting cancer, because it strengthens the body's immune system to recognize and attack cancer cells.
The immune system is a complex system of chemicals and cells that helps the body defend itself against illness and infection. One part of the immune system -- called the T-cell system -- is specially designed to recognize cancer cells. A T-cell system can recognize cells that have been modified by mutations, and have been left behind by a dying tumor cell that has not yet been destroyed by the immune system.
What a tumor cell is doing is essentially asking the immune system for help in destroying it. The problem is, the immune system can't help itself. The immune system doesn't know what it's looking for. So immunotherapy is a way of convincing the immune system to go after the tumor cells on its own.
There are several types of immunotherapy, including biologics, gene therapy and vaccines. Biologics are drugs that act on the immune system. Gene therapy is the use of genes to change the immune system. Vaccines are used to provoke an immune response against a tumor. One way to stimulate the immune system is to use a vaccine that includes a weakened form of a virus that has been modified to attack tumor cells.

**Gen 0 reference (4B):**

Immunotherapy is a type of cancer treatment that harnesses the power of the body’s own immune system to fight cancer. Unlike traditional treatments like chemotherapy or radiation, which directly attack cancer cells, immunotherapy works by enhancing the immune system’s ability to recognize and destroy cancer cells. The immune system is naturally equipped with white blood cells, such as T cells, that can identify and eliminate abnormal cells. However, cancer cells often evolve to evade detection by these cells.

Immunotherapy helps by either boosting the immune system’s activity or modifying it to better target cancer. One common approach is to use checkpoint inhibitors, which block proteins that prevent T cells from attacking cancer cells. Another method involves using monoclonal antibodies that directly target specific proteins on cancer cells, marking them for destruction. In some cases, scientists engineer T cells to be more effective against cancer, a process known as CAR-T therapy.

By strengthening the immune system’s ability to recognize and attack cancer, immunotherapy can lead to long-lasting remissions and, in some cases, even cures. It is particularly effective in cancers that have a high degree of immune system interaction, such as melanoma and certain types of lung cancer. While not a one-size-fits-all solution, immunotherapy represents a significant advancement in cancer treatment, offering new hope for patients by turning the body’s defense mechanisms into a powerful weapon against the disease.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 7.7% · EditLens-3B AI 28.6% · 264 words (ref 263) · key points conveyed 0.17 · specific errors 2 [{"sentence": 5, "kind": "quote", "item": "\"Most thermostats are bimetallic,\" says Jay Cram, a senior engineer at GE.", "correct": "No verifiable source; the quoted person and affiliation appear to be fabricated."}, {"sentence": 8, "kind": "quote", "item": "\"These are a combination of two metals with different coefficients of thermal expansion. When you heat the thermostat, the two metals expand at different rates, bending the thermostat. This is how the thermostat tells you when to turn the heating system on and off.\" Cram says a bimetallic thermostat is basically an on-off switch.", "correct": "No verifiable source; the quoted statement is attributed to a likely non\u2011existent individual."}] · fails: completeness, filler, fact_check_

Thermostats are common in homes and offices but are often overlooked. For example, the average office thermostat is set to 70 degrees Fahrenheit in the winter, and 78 in the summer. Most of us know that these temperatures are comfortable, but have you ever considered why the thermostat you have in your house or office works? If you're not sure, here's a quick and easy explanation.
"Most thermostats are bimetallic," says Jay Cram, a senior engineer at GE. "These are a combination of two metals with different coefficients of thermal expansion. When you heat the thermostat, the two metals expand at different rates, bending the thermostat. This is how the thermostat tells you when to turn the heating system on and off."
Cram says a bimetallic thermostat is basically an on-off switch. It's made of two materials -- a bimetallic strip -- that expand or contract differently depending on the temperature. For example, if a thermostat's bimetallic strip is made of copper and iron, the strip will bend more when it's made of copper because copper expands more than iron when it's heated. This causes the thermostat to turn the heating system on. Then as the temperature gets higher, the strip bends less, causing the thermostat to turn the heating system off. This process repeats itself until the temperature stabilizes.
The bimetallic strip is so precise that it's used in many other types of switches, including those found in electric locks and sprinkler systems. "The bimetallic strip is a very common device," says Cram. "They're used all over the place, in many different industries."

**Gen 0 reference (4B):**

A thermostat is a device that helps maintain a room at a consistent temperature by monitoring and responding to changes in the environment. It works by continuously measuring the current temperature of the room and comparing it to a set point, which is the desired temperature the user has chosen. If the room's temperature drops below this set point, the thermostat signals the heating system to turn on, adding warmth until the temperature rises back to the desired level. Conversely, if the temperature rises above the set point, the thermostat tells the cooling system to activate, removing heat until the room cools down to the set temperature.

This process is automatic and continuous, ensuring that the room remains within a narrow range of temperatures without requiring constant human intervention. The thermostat uses a sensor, often a thermistor or a bimetallic strip, to detect temperature changes. These sensors are sensitive and can detect even small fluctuations, allowing the thermostat to make precise adjustments. The system is designed to cycle on and off as needed, which helps conserve energy by preventing the heating or cooling system from running unnecessarily.

By maintaining a stable temperature, the thermostat improves comfort and efficiency. It prevents the room from becoming too hot or too cold, which can be uncomfortable or even harmful in extreme cases. Over time, the thermostat's ability to regulate temperature helps extend the life of the heating and cooling systems, as they are not constantly working at full capacity. In essence, the thermostat acts as a smart regulator, ensuring that the environment remains comfortable and energy-efficient.

## 4B · NOTES

### Example 1 (best yielding): p0065, sample 5

**Prompt:** Please explain: What makes a chemical bond strong or weak? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 12.6% · EditLens-3B AI 99.9% · 257 words (ref 253) · key points conveyed 1.00 · specific errors 0 · PASS_

A chemical bond's strength is determined by the amount of energy required to break it. The forces that hold atoms together influence bond strength, and the type of bond plays a role as well. Covalent bonds involve the sharing of electrons between atoms. The more electrons that are shared, the stronger the covalent bond. Smaller atoms with higher electronegativity form stronger covalent bonds because their valence electrons are closer to the nucleus and more strongly attracted to it. Ionic bonds involve the transfer of electrons between atoms. The stronger the ionic bond, the greater the charge difference between the ions and the closer they are to each other. Smaller ions with higher charges form stronger ionic bonds because they have a greater electrostatic attraction to each other. Metallic bonds involve the delocalization of electrons between metal atoms. The closer the metal atoms are packed together, the stronger the metallic bond. Bond dissociation energy is a measure of the energy required to break a bond. Stronger bonds have higher dissociation energies because they require more energy to separate the bonded atoms. Bond strength is also affected by bond length, bond order, and the types of atoms involved. Triple bonds are stronger than double or single bonds because they involve more shared electron pairs. Bond strength is a balance of attractive and repulsive forces. When attractive forces dominate, the bond is strong. When repulsive forces dominate, the bond is weak. Understanding bond strength helps to explain why some substances are stable and unreactive, while others are reactive and unstable.

**Gen 0 reference (4B):**

The strength of a chemical bond depends on the amount of energy required to break it and the forces that hold the atoms together. In covalent bonds, where atoms share electrons, the strength is influenced by the number of shared electrons and the size of the atoms involved. Bonds between smaller atoms with higher electronegativity tend to be stronger because the electrons are held more tightly. In ionic bonds, where one atom donates an electron to another, the strength is determined by the charges of the ions and the distance between them. Stronger ionic bonds occur when the ions are smaller and have higher charges, as the electrostatic attraction is more significant. 

In metallic bonds, the strength comes from the delocalized electrons that move freely among the metal ions, creating a "sea of electrons" that holds the structure together. The more closely packed the metal atoms, the stronger the bond. 

The energy required to break a bond is measured as bond dissociation energy. Stronger bonds have higher dissociation energies. Factors like bond length, bond order, and the type of atoms involved all contribute to bond strength. For example, triple bonds are stronger than double or single bonds because there are more shared electron pairs. 

Ultimately, the strength of a chemical bond is a balance of attractive forces and repulsive forces between atoms. When these forces are in favor of attraction, the bond is strong; when repulsion dominates, the bond is weak. Understanding these factors helps explain the stability and reactivity of different substances.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 97.3% · EditLens-3B AI 100.0% · 161 words (ref 263) · key points conveyed 0.92 · specific errors 0 · fails: length_

A thermostat is a smart regulator that keeps a room at a steady temperature. It’s an automatic and continuous process that doesn’t require human intervention. The thermostat starts by measuring the current room temperature using a sensor. It compares this reading to the set point temperature, which is the desired temperature you’ve programmed into the thermostat.
When the room temperature is too low, the thermostat signals the heating system to turn on. If the temperature is too high, it signals the cooling system to start. The thermostat cycles these systems on and off to maintain the set point temperature. This constant regulation helps prevent extreme temperatures, ensuring a stable and comfortable environment.
By cycling the heating and cooling systems, the thermostat also prevents unnecessary operation, which improves energy efficiency and extends the lifespan of the systems. This smart regulation means that the room temperature remains consistent, conserving energy and ensuring that the environment is always at the right temperature for comfort.

**Gen 0 reference (4B):**

A thermostat is a device that helps maintain a room at a consistent temperature by monitoring and responding to changes in the environment. It works by continuously measuring the current temperature of the room and comparing it to a set point, which is the desired temperature the user has chosen. If the room's temperature drops below this set point, the thermostat signals the heating system to turn on, adding warmth until the temperature rises back to the desired level. Conversely, if the temperature rises above the set point, the thermostat tells the cooling system to activate, removing heat until the room cools down to the set temperature.

This process is automatic and continuous, ensuring that the room remains within a narrow range of temperatures without requiring constant human intervention. The thermostat uses a sensor, often a thermistor or a bimetallic strip, to detect temperature changes. These sensors are sensitive and can detect even small fluctuations, allowing the thermostat to make precise adjustments. The system is designed to cycle on and off as needed, which helps conserve energy by preventing the heating or cooling system from running unnecessarily.

By maintaining a stable temperature, the thermostat improves comfort and efficiency. It prevents the room from becoming too hot or too cold, which can be uncomfortable or even harmful in extreme cases. Over time, the thermostat's ability to regulate temperature helps extend the life of the heating and cooling systems, as they are not constantly working at full capacity. In essence, the thermostat acts as a smart regulator, ensuring that the environment remains comfortable and energy-efficient.

## 4B · REWRITE

### Example 1 (best yielding): p0137, sample 3

**Prompt:** How does a solid-state drive store data without moving parts? Explain it in 150 to 300 words for a curious reader without a technical background. Write in plain prose paragraphs, without headings, bullet points, code or equations.

_RoBERTa AI 35.9% · EditLens-3B AI 99.9% · 269 words (ref 268) · key points conveyed 1.00 · specific errors 0 · PASS_

A solid-state drive, or SSD, is a type of storage device that uses electronic components instead of spinning disks or moving parts to store data. Think of it as a library where instead of books on shelves, you have tiny electronic memory cells arranged in a grid. Each cell can hold a bit of information, either a 0 or a 1. When you save a file on an SSD, the drive sends electrical signals to these memory cells to write the data. This data is stored in a way that allows the drive to quickly read and write information, making it much faster than traditional hard drives.

The technology behind SSDs relies on flash memory, a type of non-volatile storage. This means that the data remains stored in the memory cells even when the power is turned off. Flash memory is made up of tiny transistors that can be programmed and erased many times. Each time you save a file, the drive uses these transistors to store the information in a specific location on the drive.

Unlike a hard drive, which has a spinning disk and a read/write head that moves across the disk, an SSD has no moving parts. This makes it more durable and less likely to fail from physical shock. It also makes it faster because there's no need to wait for a disk to spin or for a head to move. Instead, the data is accessed directly from the memory cells, which can be read and written in milliseconds. This makes SSDs ideal for computers, phones, and other devices where speed and reliability are important.

**Gen 0 reference (4B):**

A solid-state drive, or SSD, stores data using electronic components instead of spinning disks or moving parts. Imagine a library where instead of books on shelves, you have tiny electronic memory cells. These cells are arranged in a grid, like a chessboard, and each one can hold a bit of information—either a 0 or a 1. When you save a file on an SSD, the drive sends electrical signals to these memory cells to write the data. The data is stored in a way that allows the drive to quickly read and write information, making it much faster than traditional hard drives.

The key to this technology is the use of flash memory, a type of non-volatile storage. This means that even when the power is turned off, the data remains stored in the memory cells. Flash memory is made up of tiny transistors that can be programmed and erased many times. Each time you save a file, the drive uses these transistors to store the information in a specific location on the drive.

Unlike a hard drive, which has a spinning disk and a read/write head that moves across the disk, an SSD has no moving parts. This means it is more durable and less likely to fail from physical shock. It also makes it faster because there's no need to wait for a disk to spin or for a head to move. Instead, the data is accessed directly from the memory cells, which can be read and written in milliseconds. This makes SSDs ideal for computers, phones, and other devices where speed and reliability are important.

### Example 2 (random): p0387, sample 0

**Prompt:** Please explain: How does a thermostat keep a room at a steady temperature? Aim for 150-300 words of clear prose (no lists, headings, code or formulas).

_RoBERTa AI 99.9% · EditLens-3B AI 100.0% · 263 words (ref 263) · key points conveyed 1.00 · specific errors 0 · PASS_

A thermostat is a device that helps maintain a room at a consistent temperature by monitoring and responding to changes in the environment. It works by continuously measuring the current temperature of the room and comparing it to a set point, which is the desired temperature the user has chosen. If the room's temperature drops below this set point, the thermostat signals the heating system to turn on, adding warmth until the temperature rises back to the desired level. Conversely, if the temperature rises above the set point, the thermostat tells the cooling system to activate, removing heat until the room cools down to the set temperature.

This process is automatic and continuous, ensuring that the room remains within a narrow range of temperatures without requiring constant human intervention. The thermostat uses a sensor, often a thermistor or a bimetallic strip, to detect temperature changes. These sensors are sensitive and can detect even small fluctuations, allowing the thermostat to make precise adjustments. The system is designed to cycle on and off as needed, which helps conserve energy by preventing the heating or cooling system from running unnecessarily.

By maintaining a stable temperature, the thermostat improves comfort and efficiency. It prevents the room from becoming too hot or too cold, which can be uncomfortable or even harmful in extreme cases. Over time, the thermostat's ability to regulate temperature helps extend the life of the heating and cooling systems, as they are not constantly working at full capacity. In essence, the thermostat acts as a smart regulator, ensuring that the environment remains comfortable and energy-efficient.

**Gen 0 reference (4B):**

A thermostat is a device that helps maintain a room at a consistent temperature by monitoring and responding to changes in the environment. It works by continuously measuring the current temperature of the room and comparing it to a set point, which is the desired temperature the user has chosen. If the room's temperature drops below this set point, the thermostat signals the heating system to turn on, adding warmth until the temperature rises back to the desired level. Conversely, if the temperature rises above the set point, the thermostat tells the cooling system to activate, removing heat until the room cools down to the set temperature.

This process is automatic and continuous, ensuring that the room remains within a narrow range of temperatures without requiring constant human intervention. The thermostat uses a sensor, often a thermistor or a bimetallic strip, to detect temperature changes. These sensors are sensitive and can detect even small fluctuations, allowing the thermostat to make precise adjustments. The system is designed to cycle on and off as needed, which helps conserve energy by preventing the heating or cooling system from running unnecessarily.

By maintaining a stable temperature, the thermostat improves comfort and efficiency. It prevents the room from becoming too hot or too cold, which can be uncomfortable or even harmful in extreme cases. Over time, the thermostat's ability to regulate temperature helps extend the life of the heating and cooling systems, as they are not constantly working at full capacity. In essence, the thermostat acts as a smart regulator, ensuring that the environment remains comfortable and energy-efficient.
