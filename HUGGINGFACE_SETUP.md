# Hugging Face API Setup Guide

## Quick Start

This guide will help you set up the Hugging Face API for AI-powered recommendations in the CO2 Emissions Model.

## Step 1: Create a Hugging Face Account

1. Go to https://huggingface.co/join
2. Sign up for a free account
3. Verify your email address

## Step 2: Generate an API Token

1. Log in to your Hugging Face account
2. Go to https://huggingface.co/settings/tokens
3. Click **"New token"**
4. Configure your token:
   - **Name**: Give it a descriptive name (e.g., "CO2 Model API")
   - **Type**: Select **"Read"** (sufficient for inference)
5. Click **"Generate token"**
6. **Copy the token immediately** - you won't be able to see it again!

## Step 3: Set Environment Variable

### On Linux/Mac:

```bash
export HUGGINGFACE_API_KEY='hf_your_token_here'
```

To make it permanent, add to your `~/.bashrc` or `~/.zshrc`:

```bash
echo 'export HUGGINGFACE_API_KEY="hf_your_token_here"' >> ~/.bashrc
source ~/.bashrc
```

### On Windows (Command Prompt):

```cmd
set HUGGINGFACE_API_KEY=hf_your_token_here
```

### On Windows (PowerShell):

```powershell
$env:HUGGINGFACE_API_KEY="hf_your_token_here"
```

To make it permanent on Windows:
1. Search for "Environment Variables" in Start Menu
2. Click "Edit the system environment variables"
3. Click "Environment Variables" button
4. Under "User variables", click "New"
5. Variable name: `HUGGINGFACE_API_KEY`
6. Variable value: `hf_your_token_here`
7. Click OK

### Using .env File (Alternative):

Create a `.env` file in your project directory:

```
HUGGINGFACE_API_KEY=hf_your_token_here
```

Then install python-dotenv:
```bash
pip install python-dotenv
```

## Step 4: Test Your Setup

Run the test script to verify your API key works:

```bash
python ai_recommendations.py
```

You should see:
```
✓ API key found, testing connection...
✓ Connection successful!
```

## Step 5: Run the Full Model

Now you can run the complete model with AI recommendations:

```bash
python co2_emissions_model.py
```

## What You'll Get

With the AI integration enabled, you'll receive:

1. **Emission Level Analysis** - AI interprets what different emission levels mean
2. **Actionable Recommendations** - Specific strategies for reducing emissions
3. **Model Reliability Assessment** - AI evaluates how trustworthy the predictions are
4. **Policy Recommendations** - High-level strategic guidance for city planners
5. **SDG 11 Impact Statements** - How your actions contribute to sustainability goals

## Example Output

```
AI-POWERED RECOMMENDATIONS
======================================================================

1. EMISSION LEVEL ANALYSIS
----------------------------------------------------------------------

High Emission Level:
  These elevated CO2 levels indicate significant industrial activity
  and urban development. Immediate intervention needed to prevent
  further environmental degradation and support SDG 11 targets.

2. ACTIONABLE RECOMMENDATIONS
----------------------------------------------------------------------

For High Emission Areas:
  1. Implement green building codes for new construction
  2. Expand public transit infrastructure to reduce vehicle emissions
  3. Incentivize renewable energy adoption in industrial zones
  4. Create urban green spaces to offset carbon footprint

...
```

## Troubleshooting

### "API key not found" Error

Make sure you've set the environment variable correctly:
```bash
echo $HUGGINGFACE_API_KEY  # Should display your token
```

### "Connection failed" Error

- Check your internet connection
- Verify your token has read permissions
- Try generating a new token

### "Model loading" Takes Long

- First API call may take 20-30 seconds as Hugging Face loads the model
- Subsequent calls will be faster
- This is normal behavior

### Rate Limits

- Free tier: ~1000 requests per day
- If you hit rate limits, wait an hour or upgrade to Pro

## API Costs

**Good news**: The Hugging Face Inference API is **FREE** for most use cases!

- Free tier is sufficient for development and small projects
- No credit card required
- Rate limits are generous for research/education

## Security Best Practices

- **Never commit your API key to Git**
- Add `.env` to your `.gitignore` file
- Use environment variables, not hardcoded values
- Rotate your token periodically
- Use read-only tokens when possible

## Need Help?

- Hugging Face Documentation: https://huggingface.co/docs
- API Status: https://status.huggingface.co
- Community Forum: https://discuss.huggingface.co

## Model Information

This project uses **Mistral-7B-Instruct-v0.2**, a powerful open-source language model:
- 7 billion parameters
- Optimized for instruction following
- Great for generating recommendations and analysis
- Free to use via Hugging Face Inference API

You can explore the model here: https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2
