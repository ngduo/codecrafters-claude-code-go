package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
)

const (
	ToolCallTypeFunction = "function"

	ToolCallNameRead = "read"
)

type ReadToolCallArgs struct {
	FilePath string `json:"file_path"`
}

func main() {
	var prompt string
	flag.StringVar(&prompt, "p", "", "Prompt to send to LLM")
	flag.Parse()

	if prompt == "" {
		panic("Prompt must not be empty")
	}

	apiKey := os.Getenv("OPENROUTER_API_KEY")
	baseUrl := os.Getenv("OPENROUTER_BASE_URL")
	if baseUrl == "" {
		baseUrl = "https://openrouter.ai/api/v1"
	}

	if apiKey == "" {
		panic("Env variable OPENROUTER_API_KEY not found")
	}

	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseUrl))
	resp, err := client.Chat.Completions.New(context.Background(),
		openai.ChatCompletionNewParams{
			Model: "anthropic/claude-haiku-4.5",
			Messages: []openai.ChatCompletionMessageParamUnion{
				{
					OfUser: &openai.ChatCompletionUserMessageParam{
						Content: openai.ChatCompletionUserMessageParamContentUnion{
							OfString: openai.String(prompt),
						},
					},
				},
			},
			Tools: []openai.ChatCompletionToolUnionParam{
				{
					OfFunction: &openai.ChatCompletionFunctionToolParam{
						Type: ToolCallTypeFunction,
						Function: openai.FunctionDefinitionParam{
							Name:        ToolCallNameRead,
							Description: openai.String("Read and return the contents of a file"),
							Parameters: openai.FunctionParameters{
								"type": "object",
								"properties": map[string]any{
									"file_path": map[string]any{
										"type":        "string",
										"description": "the path to the file to read",
									},
								},
								"required": []string{"file_path"},
							},
						},
					},
				},
			},
		},
	)
	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}
	if len(resp.Choices) == 0 {
		panic("No choices in response")
	}

	// You can use print statements as follows for debugging, they'll be visible when running tests.
	fmt.Fprintln(os.Stderr, "Logs from your program will appear here!")

	if len(resp.Choices[0].Message.ToolCalls) == 0 {
		fmt.Print(resp.Choices[0].Message.Content)
		return
	}

	toolCall := resp.Choices[0].Message.ToolCalls[0]

	if toolCall.Type == ToolCallTypeFunction && toolCall.Function.Name == ToolCallNameRead {
		args := &ReadToolCallArgs{}

		if uErr := json.Unmarshal([]byte(toolCall.Function.Arguments), args); uErr != nil {
			panic(uErr)
		}

		fileContents := readFile(args.FilePath)

		_, wErr := os.Stdout.Write(fileContents)
		if wErr != nil {
			panic(wErr)
		}
	}
}

func readFile(filePath string) []byte {
	data, err := os.ReadFile(filePath)
	if err != nil {
		panic(err)
	}

	return data
}
