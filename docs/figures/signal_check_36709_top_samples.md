# Highest-reward samples (pre-RL signal check)

## 1. p0375 sample 6 — reward 0.850

human_score 0.1259 (h_log 0.850), quality gate 1.000, surface gate 1.000; judge: missing 2/14 key points, factual errors 0 (confirmed by NLI 0), filler 0, ending complete True; NLI coverage 0.68; words 256 vs reference 240

**Prompt:** How do pressure cookers cook food faster? Explain it in 150 to 300 words for a curious reader without a technical background. Write in plain prose paragraphs, without headings, bullet points, code or equations.

**Sample:**

Pressure cookers cook food faster because they trap steam inside a sealed container, which creates a lot of pressure. This pressure makes the water inside the cooker boil at a temperature higher than 100 degrees Celsius, which is the usual boiling point of water at sea level. When water boils, it turns into steam, and that steam is what helps cook the food. But in a pressure cooker, the lid is sealed, so the steam can't escape. This means the pressure inside the cooker keeps increasing, and the temperature stays high. Because the water is hotter, it can cook food more quickly.

This higher temperature helps break down the food more efficiently. For example, tough meats and legumes take longer to cook because their fibers are hard to break down. With the higher temperature inside the pressure cooker, these foods cook through more quickly. The pressure also helps the heat move more effectively throughout the pot, so the food is cooked evenly.

Another thing that makes pressure cooking fast is that it uses less water. In a regular pot, you need a lot of water to cook food, but in a pressure cooker, you can use much less. This means the food doesn't take as long to reach the right temperature. Also, because the pressure is high, the food doesn't need to be kept at a high temperature for as long as it would in a regular pot. All these factors work together to make pressure cooking a faster and more efficient way to cook food.

**Gen 0 reference** (human_score 0.055932):

Pressure cookers cook food faster because they trap steam inside a sealed container, which creates a lot of pressure. This pressure raises the boiling point of water higher than 100 degrees Celsius, which is the temperature at which water normally boils. When the water boils at a higher temperature, it can cook food more quickly. Think of it like a hot oven—higher heat means food gets done faster.

Inside a pressure cooker, the lid is sealed, so the steam can’t escape. As the steam builds up, it pushes against the lid, creating pressure. This pressure makes the water stay in a liquid state even when it’s hotter than usual. The higher temperature speeds up the cooking process, helping to soften vegetables, cook meat, and make dishes ready in much less time than they would take in a regular pot.

Because the pressure is high, the food is also cooked more evenly. The heat is distributed more effectively, and the food doesn’t get overcooked or burnt. This is especially helpful for tough cuts of meat or dense vegetables that take a long time to become tender.

Using a pressure cooker is also more energy-efficient. Since the water is already hot and the pressure keeps it that way, the cooker uses less energy than a regular pot that has to heat water from scratch. So, a pressure cooker is a smart way to cook food faster, more efficiently, and with better results.

## 2. p0154 sample 12 — reward 0.833

human_score 0.0997 (h_log 0.833), quality gate 1.000, surface gate 1.000; judge: missing 3/15 key points, factual errors 0 (confirmed by NLI 0), filler 0, ending complete True; NLI coverage 0.76; words 282 vs reference 285

**Prompt:** How do QR codes store information and still work when partly damaged? Explain it in 150 to 300 words for a curious reader without a technical background. Write in plain prose paragraphs, without headings, bullet points, code or equations.

**Sample:**

QR codes are like special squares that can hold a lot of information, such as website addresses or text. They work by using a grid of black and white squares, which look like a pattern when you scan them with a phone or a camera. The key thing is that the code is designed in a way that makes it possible to read even if part of it is missing or damaged. Imagine a puzzle—some pieces might be missing, but the overall shape and pattern are still recognizable.

The QR code starts with a set of basic patterns that help the scanner know where to start reading. These patterns are like markers that tell the device where the code begins. Even if part of the code is damaged, the scanner can still find these markers and use them to locate the start of the information. Once it finds the start, it uses the repeating patterns in the code to figure out what the information is. These patterns are designed to repeat in a way that allows the scanner to check and correct for any errors, much like how a book can still be read even if a few letters are missing.

Another thing that helps is the error correction feature built into QR codes. This means that even if a large part of the code is damaged, the scanner can still read the majority of the information. It’s like having a backup of the information in different parts of the code. So even if one part is missing, the scanner can use other parts to get the full message. This makes QR codes very reliable and useful, even when they’re not perfect.

**Gen 0 reference** (human_score 0.046012):

QR codes are like special squares that hold information, much like a puzzle. When you scan a QR code with a phone or a camera, it reads the pattern of black and white lines and squares. These lines and squares are arranged in a way that tells the scanner what the code means. Even if part of the code is damaged or missing, the scanner can still figure out the rest because the design is built with a lot of repetition and balance. It’s like having a book where each page has the same pattern, so even if one page is torn, the reader can still understand the rest.

The QR code starts with a pattern in the corners, which helps the scanner know where to begin. Then, there are rows and columns of small squares that form a grid. This grid is divided into sections, and each section has a specific pattern that represents a part of the message. The scanner looks for these patterns and uses them to decode the information. If some parts are missing, the scanner can still match the remaining parts to the correct sections, allowing it to read the whole message.

Another thing that helps is the error correction. QR codes are designed so that even if a portion is damaged, the scanner can still reconstruct the original data. This is similar to how a book can still be read even if a few pages are missing. The code includes extra information that helps it recover from errors, making it very reliable even when it's not perfect. So, even if a QR code is partly damaged, it can still work because of its clever design and built-in error correction.

## 3. p0375 sample 13 — reward 0.832

human_score 0.0985 (h_log 0.832), quality gate 1.000, surface gate 1.000; judge: missing 3/14 key points, factual errors 0 (confirmed by NLI 0), filler 1, ending complete True; NLI coverage 0.70; words 233 vs reference 240

**Prompt:** How do pressure cookers cook food faster? Explain it in 150 to 300 words for a curious reader without a technical background. Write in plain prose paragraphs, without headings, bullet points, code or equations.

**Sample:**

Pressure cookers cook food faster because they trap steam inside a sealed container, which increases the temperature inside the cooker. Normally, water boils at 100°C (212°F), but in a pressure cooker, the steam pressure is higher, so the water stays liquid at a higher temperature. This means the food can get hotter and cook more quickly. 

When you put food in a pressure cooker and cover it, the steam can’t escape, so it builds up pressure. This pressure makes the water hotter than regular boiling, which speeds up the cooking process. Because the food is hotter, it cooks faster, and it also becomes more tender because the high pressure helps break down the fibers in the food. 

Foods that usually take hours to cook, like beans or meat, can be ready in just a few minutes with a pressure cooker. This is especially useful for busy people who want to eat quickly. The high pressure also helps preserve more nutrients, as the food doesn’t have to be boiled for as long. 

Another thing is that the pressure cooker uses less water, so it doesn’t take as long to heat up. Plus, the tight seal prevents the food from drying out, which helps keep it moist and flavorful. So, basically, a pressure cooker is like a super-powered pot that can cook food much faster by using both heat and pressure to speed things up.

**Gen 0 reference** (human_score 0.055932):

Pressure cookers cook food faster because they trap steam inside a sealed container, which creates a lot of pressure. This pressure raises the boiling point of water higher than 100 degrees Celsius, which is the temperature at which water normally boils. When the water boils at a higher temperature, it can cook food more quickly. Think of it like a hot oven—higher heat means food gets done faster.

Inside a pressure cooker, the lid is sealed, so the steam can’t escape. As the steam builds up, it pushes against the lid, creating pressure. This pressure makes the water stay in a liquid state even when it’s hotter than usual. The higher temperature speeds up the cooking process, helping to soften vegetables, cook meat, and make dishes ready in much less time than they would take in a regular pot.

Because the pressure is high, the food is also cooked more evenly. The heat is distributed more effectively, and the food doesn’t get overcooked or burnt. This is especially helpful for tough cuts of meat or dense vegetables that take a long time to become tender.

Using a pressure cooker is also more energy-efficient. Since the water is already hot and the pressure keeps it that way, the cooker uses less energy than a regular pot that has to heat water from scratch. So, a pressure cooker is a smart way to cook food faster, more efficiently, and with better results.

## 4. p0406 sample 7 — reward 0.829

human_score 0.0942 (h_log 0.829), quality gate 1.000, surface gate 1.000; judge: missing 1/10 key points, factual errors 0 (confirmed by NLI 0), filler 0, ending complete True; NLI coverage 0.59; words 238 vs reference 222

**Prompt:** What is inflation and why does it erode the value of savings? I'd like a short explanatory answer, between 150 and 300 words, written as flowing prose rather than a list. Please avoid code and equations.

**Sample:**

Inflation is the steady increase in the general price level of goods and services over time, meaning that each unit of currency buys less than it did previously. It’s not just about one item getting more expensive; it’s about the overall cost of living rising. When inflation occurs, the same amount of money will purchase fewer goods and services than before. This means that the value of money decreases over time, which is why inflation can erode the value of savings.

Savings, whether in a bank account, in a physical savings bond, or in a more traditional form like a piggy bank, are often held in cash or financial assets that don’t automatically keep up with inflation. If interest rates on savings accounts are lower than the rate of inflation, the money in the account actually loses value over time. For example, if you save $10,000 and the inflation rate is 3% per year, after a decade, that $10,000 will have lost significant value in real terms—its purchasing power will be much less than it was at the start. This is why it’s important to invest wisely, to find ways to grow savings at a rate that outpaces inflation. Without such measures, the effort and time put into saving can be undermined by the steady, silent drain of inflation. Understanding how inflation works helps people make better financial decisions and protect their savings from being eroded over time.

**Gen 0 reference** (human_score 0.000151):

Inflation is the steady increase in the general price level of goods and services over time, meaning that each unit of currency buys less than it did before. It’s not just about one item getting more expensive; it’s about the overall cost of living rising. When inflation occurs, the same amount of money can buy fewer goods and services, which directly affects people’s purchasing power. This is especially true for savings, which are meant to preserve value over time. If the money in a savings account doesn’t earn enough interest to keep up with inflation, its real value—what it can actually buy—declines. For example, if you save $10,000 and the inflation rate is 3% per year, after a decade, that money would have lost about 22% of its real value. This erosion of value means that savings can shrink over time, making it harder to maintain the same standard of living. Inflation also affects investments, as returns on assets like stocks or real estate may not keep pace with rising prices. While some investments can outperform inflation, many people, especially those with fixed incomes, find themselves in a losing position. Understanding inflation is key to managing money wisely, as it highlights the importance of saving, investing, and planning for the future in a way that accounts for the changing value of money.

## 5. p0408 sample 2 — reward 0.800

human_score 0.0630 (h_log 0.800), quality gate 1.000, surface gate 1.000; judge: missing 0/14 key points, factual errors 0 (confirmed by NLI 0), filler 0, ending complete True; NLI coverage 0.78; words 250 vs reference 238

**Prompt:** What is supply and demand and how does it set prices? Explain it in 150 to 300 words for a curious reader without a technical background. Write in plain prose paragraphs, without headings, bullet points, code or equations.

**Sample:**

Supply and demand is a simple way to understand how prices work in the marketplace. Imagine you're at a store, and you see something you want to buy. The price of that item is determined by two things: how many people want it (demand) and how many sellers are willing to provide it (supply). If many people want a product but not many people are selling it, the price tends to go up. This is because the desire for the item is high, and sellers can charge more because there's not enough supply. On the other hand, if there are a lot of sellers and not many people want the product, the price usually goes down. Sellers are willing to lower the price to get buyers to purchase the item.

When the amount of a product available (supply) and the number of people wanting it (demand) are in balance, the price stabilizes. If more people want something than there are supplies, prices rise. If there's a lot of supply but not much demand, prices fall. This system helps decide what things cost and how much people are willing to pay for them. It's not always perfect, but it's a big part of how markets work. It's a natural way for buyers and sellers to meet each other, making trade fair and efficient. So next time you go shopping, think about how the price of what you're buying is influenced by how many people want it and how much is available.

**Gen 0 reference** (human_score 0.055568):

Supply and demand are two forces that help determine the price of goods and services in a market. When people want to buy something, that’s demand. If more people want a product, the price tends to go up because there’s more interest. On the other hand, supply is how much of a product is available. If there’s a lot of a product available, the price might go down because there’s less competition for it.

The price of something is usually where the number of people wanting it (demand) meets the amount available (supply). If many people want something and not enough of it is available, the price goes up. If there’s a lot of it available and not many people want it, the price goes down. This balance between what people want and what is available helps set the price in the market.

For example, if there’s a popular new video game, many people might want to buy it, increasing demand. But if only a few games are made, the supply is low, so the price is high. If the game becomes popular and more copies are made, the supply increases, and the price might go down. This system helps decide how much people pay for things based on how much they want and how much is available. It’s a way for the market to figure out fair prices without someone telling everyone exactly how much to pay.
