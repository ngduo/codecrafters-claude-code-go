package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/shared/constant"
)

const (
	RoleUser      = "user"
	RoleAssistant = "assistant"
	RoleTool      = "tool"

	ToolCallTypeFunction = "function"

	ToolCallNameRead  = "read"
	ToolCallNameWrite = "write"
	ToolCallNameBash  = "bash"
)

type ReadToolCallArgs struct {
	FilePath string `json:"file_path"`
}

type WriteToolCallArgs struct {
	FilePath string `json:"file_path"`
	Content  string `json:"content"`
}

type BashToolCallArgs struct {
	Command string `json:"command"`
}

type Message struct {
	Role       string      `json:"type"`
	Content    string      `json:"content"`
	ToolCallID string      `json:"tool_call_id"`
	ToolCalls  []*ToolCall `json:"tool_calls"`
}

type ToolCall struct {
	ID       string            `json:"id"`
	Type     string            `json:"type"`
	Function *ToolCallFunction `json:"function"`
}

type ToolCallFunction struct {
	Name      string `json:"name"`
	Arguments string `json:"arguments"`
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
	modelName := os.Getenv("OPENROUTER_MODEL_NAME")

	if modelName == "" {
		modelName = "anthropic/claude-haiku-4.5"
	}

	if baseUrl == "" {
		baseUrl = "https://openrouter.ai/api/v1"
	}

	if apiKey == "" {
		panic("Env variable OPENROUTER_API_KEY not found")
	}

	executeAgentLoop(prompt, apiKey, baseUrl, modelName)
}

func executeAgentLoop(prompt string, apiKey string, baseUrl string, modelName string) {
	var messages []*Message

	messages = append(messages, &Message{
		Role:    RoleUser,
		Content: prompt,
	})

	for {
		resp := callModel(apiKey, baseUrl, messages, modelName)

		if len(resp.Choices) == 0 {
			panic("No choices in response")
		}

		// If there is no tool call, then the response is the final message
		if len(resp.Choices[0].Message.ToolCalls) == 0 {
			messages = append(messages, &Message{
				Role:    RoleAssistant,
				Content: resp.Choices[0].Message.Content,
			})

			fmt.Print(resp.Choices[0].Message.Content)
			break
		}

		// Otherwise, the response is the assistant message with the tool call
		toolCall := resp.Choices[0].Message.ToolCalls[0]
		messages = append(messages, &Message{
			Role: RoleAssistant,
			ToolCalls: []*ToolCall{
				{
					ID:   toolCall.ID,
					Type: toolCall.Type,
					Function: &ToolCallFunction{
						Name:      toolCall.Function.Name,
						Arguments: toolCall.Function.Arguments,
					},
				},
			},
		})

		switch toolCall.Function.Name {
		case ToolCallNameRead:
			args := &ReadToolCallArgs{}

			if uErr := json.Unmarshal([]byte(toolCall.Function.Arguments), args); uErr != nil {
				panic(uErr)
			}

			fileContents := readFile(args.FilePath)

			// Add the tool call result to the messages
			messages = append(messages, &Message{
				Role:       RoleTool,
				Content:    string(fileContents),
				ToolCallID: toolCall.ID,
			})
		case ToolCallNameWrite:
			args := &WriteToolCallArgs{}

			if uErr := json.Unmarshal([]byte(toolCall.Function.Arguments), args); uErr != nil {
				panic(uErr)
			}

			if wErr := writeFile(args.FilePath, args.Content); wErr != nil {
				panic(wErr)
			}

			messages = append(messages, &Message{
				Role:       RoleTool,
				Content:    "File written successfully",
				ToolCallID: toolCall.ID,
			})
		case ToolCallNameBash:
			args := &BashToolCallArgs{}

			if uErr := json.Unmarshal([]byte(toolCall.Function.Arguments), args); uErr != nil {
				panic(uErr)
			}

			output := execCommand(args.Command)

			messages = append(messages, &Message{
				Role:       RoleTool,
				Content:    output,
				ToolCallID: toolCall.ID,
			})
		}
	}
}

func callModel(apiKey string, baseUrl string, prompts []*Message, modelName string) *openai.ChatCompletion {
	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseUrl))
	messages := prepareModelMessages(prompts)
	tools := prepareModelTools()

	resp, err := client.Chat.Completions.New(context.Background(),
		openai.ChatCompletionNewParams{
			Model:    modelName,
			Messages: messages,
			Tools:    tools,
		},
	)

	if err != nil {
		fmt.Fprintf(os.Stderr, "error: %v\n", err)
		os.Exit(1)
	}

	return resp
}

func prepareModelMessages(prompts []*Message) []openai.ChatCompletionMessageParamUnion {
	var modelMessages []openai.ChatCompletionMessageParamUnion

	for _, prompt := range prompts {
		switch prompt.Role {
		case RoleUser:
			modelMessages = append(modelMessages, openai.ChatCompletionMessageParamUnion{
				OfUser: &openai.ChatCompletionUserMessageParam{
					Content: openai.ChatCompletionUserMessageParamContentUnion{
						OfString: openai.String(prompt.Content),
					},
				},
			})
		case RoleAssistant:
			modelMessages = append(modelMessages, openai.ChatCompletionMessageParamUnion{
				OfAssistant: &openai.ChatCompletionAssistantMessageParam{
					ToolCalls: []openai.ChatCompletionMessageToolCallUnionParam{
						{
							OfFunction: &openai.ChatCompletionMessageFunctionToolCallParam{
								ID:   prompt.ToolCalls[0].ID,
								Type: constant.Function(prompt.ToolCalls[0].Type),
								Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{
									Name:      prompt.ToolCalls[0].Function.Name,
									Arguments: prompt.ToolCalls[0].Function.Arguments,
								},
							},
						},
					},
				},
			})
		case RoleTool:
			modelMessages = append(modelMessages, openai.ChatCompletionMessageParamUnion{
				OfTool: &openai.ChatCompletionToolMessageParam{
					Content: openai.ChatCompletionToolMessageParamContentUnion{
						OfString: openai.String(prompt.Content),
					},
					ToolCallID: prompt.ToolCallID,
				},
			})
		}
	}

	return modelMessages
}

func prepareModelTools() []openai.ChatCompletionToolUnionParam {
	return []openai.ChatCompletionToolUnionParam{
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Type: ToolCallTypeFunction,
				Function: openai.FunctionDefinitionParam{
					Name:        ToolCallNameRead,
					Description: openai.String("Read and return the contents of a file"),
					Parameters: openai.FunctionParameters{
						"type":     "object",
						"required": []string{"file_path"},
						"properties": map[string]any{
							"file_path": map[string]any{
								"type":        "string",
								"description": "the path to the file to read",
							},
						},
					},
				},
			},
		},
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Type: ToolCallTypeFunction,
				Function: openai.FunctionDefinitionParam{
					Name:        ToolCallNameWrite,
					Description: openai.String("Write contents to a file"),
					Parameters: openai.FunctionParameters{
						"type":     "object",
						"required": []string{"file_path", "content"},
						"properties": map[string]any{
							"file_path": map[string]any{
								"type":        "string",
								"description": "the path of the file to write to",
							},
							"content": map[string]any{
								"type":        "string",
								"description": "the content to write to the file",
							},
						},
					},
				},
			},
		},
		{
			OfFunction: &openai.ChatCompletionFunctionToolParam{
				Type: ToolCallTypeFunction,
				Function: openai.FunctionDefinitionParam{
					Name:        ToolCallNameBash,
					Description: openai.String("Execute a shell command"),
					Parameters: openai.FunctionParameters{
						"type":     "object",
						"required": []string{"command"},
						"properties": map[string]any{
							"command": map[string]any{
								"type":        "string",
								"description": "the command to execute",
							},
						},
					},
				},
			},
		},
	}
}

func readFile(filePath string) []byte {
	data, err := os.ReadFile(filePath)
	if err != nil {
		panic(err)
	}

	return data
}

func writeFile(filePath string, content string) error {
	return os.WriteFile(filePath, []byte(content), 0644)
}

func execCommand(command string) string {
	cmdOutput, _ := exec.Command("bash", "-c", command).CombinedOutput()

	return string(cmdOutput)
}
